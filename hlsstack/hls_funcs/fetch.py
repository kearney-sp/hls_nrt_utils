import requests as r
import os
import time
from netrc import netrc, NetrcParseError
import stackstac
from datetime import datetime, timedelta
import numpy as np
import xarray as xr
import certifi
from pyproj import Transformer

# Dictionary (i.e., look-up table; LUT) of the HLS product bands mapped to names
lut = {'HLSS30':
       {'B01': 'COASTAL-AEROSOL',
        'B02': 'BLUE', 
        'B03': 'GREEN', 
        'B04': 'RED', 
        'B05': 'RED-EDGE1',
        'B06': 'RED-EDGE2', 
        'B07': 'RED-EDGE3',
        'B08': 'NIR-Broad',
        'B8A': 'NIR1', 
        'B09': 'WATER-VAPOR',
        'B10': 'CIRRUS',
        'B11': 'SWIR1', 
        'B12': 'SWIR2', 
        'Fmask': 'FMASK',
        'SZA': 'SZA',
        'SAA': 'SAA',
        'VZA': 'VZA',
        'VAA': 'VAA'},
       'HLSL30': 
       {'B01': 'COASTAL-AEROSOL',
        'B02': 'BLUE', 
        'B03': 'GREEN', 
        'B04': 'RED', 
        'B05': 'NIR1',
        'B06': 'SWIR1',
        'B07': 'SWIR2', 
        'B09': 'CIRRUS', 
        'B10': 'TIR1', 
        'B11': 'TIR2', 
        'Fmask': 'FMASK',
        'SZA': 'SZA',
        'SAA': 'SAA',
        'VZA': 'VZA',
        'VAA': 'VAA'}}

# List of all available/acceptable band names
all_bands = ['ALL',
             'COASTAL-AEROSOL',
             'BLUE',
             'GREEN',
             'RED',
             'RED-EDGE1',
             'RED-EDGE2',
             'RED-EDGE3',
             'NIR1',
             'SWIR1',
             'SWIR2',
             'CIRRUS',
             'TIR1',
             'TIR2',
             'WATER-VAPOR',
             'FMASK']

# list of just the bands currently used in functions
needed_bands = ['BLUE',
                'GREEN',
                'RED',
                'NIR1',
                'SWIR1',
                'SWIR2',
                'FMASK',
                'SZA',
                'SAA',
                'VZA',
                'VAA']


def _has_band_assets(item, coll_key):
    """True if the STAC item carries any of the band assets build_xr asks
    stackstac for. A `metadata`-only item is useless to the stack."""
    table = lut.get(coll_key, {})
    want = [a for a in table if table[a] in needed_bands]
    return any(a in item.get('assets', {}) for a in want)


COG_TYPE = 'image/tiff; application=geotiff; profile=cloud-optimized'


def _assets_from_cmr_metadata(item, debug=False):
    """Rebuild a granule's band assets from its own CMR UMM record.

    The `metadata` asset CMR-STAC always emits points at
    /search/concepts/<concept-id>.xml; the same concept served as .umm_json
    carries RelatedUrls, and every `GET DATA` .tif URL there is a band. The UMM
    record is the authoritative granule metadata -- verified identical between a
    granule CMR-STAC expands and one it does not (same keys, same 41
    AdditionalAttributes, same 18 GET DATA urls) -- so this reconstructs exactly
    what the STAC response should have contained. It also recovers the four
    angle bands (SZA/SAA/VZA/VAA) that LPDAAC's own per-granule _stac.json
    omits but `needed_bands` requires.

    Returns {} if anything is missing, so the caller can leave the item alone.
    """
    href = item.get('assets', {}).get('metadata', {}).get('href', '')
    if '/concepts/' not in href:
        return {}
    try:
        umm = r.get(href.rsplit('.', 1)[0] + '.umm_json').json()
    except Exception as exc:
        print('Warning: UMM fetch failed for {}: {!r}'.format(item.get('id'), exc))
        return {}
    assets = {}
    for ru in umm.get('RelatedUrls', []):
        url = ru.get('URL', '')
        if ru.get('Type') == 'GET DATA' and url.endswith('.tif'):
            # ...<granule-id>.<BAND>.tif -- the band key matches `lut`'s
            assets[url.rsplit('.', 2)[-2]] = {
                'href': url, 'type': COG_TYPE, 'roles': ['data']}
    return assets


def _get_cmr_stac_page(url, coll_key, max_tries=6, retry_delay=5):
    """GET one CMR-STAC page, retrying until it is a real result page.

    CMR-STAC intermittently answers HTTP 500 with a JSON body of
    `{'errors': ['Oops! Something has gone wrong...']}` -- measured on
    T13TEF's 2025 window in Oct 2026 at 8 of 40 page requests, each failing
    after ~29s, so all 8 back-to-back full searches came back short (0 to
    1200 of 1627 S30 items). That body parses fine and has
    no `features`, so read as `.get('features', [])` it is indistinguishable
    from the empty page that ends a search: pagination stopped there and
    returned whatever pages had arrived, with no error and no check against
    `context.matched`. Which page failed varied run to run, so the same
    search lost a different number of dates each time.

    Retrying the same url is safe: CMR's `next` link carries its search-after
    cursor in the url itself, so re-requesting a page is idempotent. Raises
    after `max_tries`, so the caller's own retry restarts the whole search
    rather than accepting a short result.
    """
    for attempt in range(1, max_tries + 1):
        try:
            resp = r.get(url, timeout=120)
            body = resp.json()
        except Exception as exc:
            why = repr(exc)
        else:
            if resp.status_code == 200 and 'features' in body:
                return body
            why = 'HTTP {}: {}'.format(
                resp.status_code,
                body.get('errors', body) if isinstance(body, dict) else body)
        if attempt < max_tries:
            print('   CMR-STAC {} page failed ({}); retrying in {}s '
                  '(attempt {}/{})'.format(coll_key, why, retry_delay * attempt,
                                           attempt, max_tries))
            time.sleep(retry_delay * attempt)
    raise RuntimeError('CMR-STAC {} page failed {} times, last: {}'.format(
        coll_key, max_tries, why))


def _paginate_cmr_stac(url, lim, coll_key, debug=False):
    """Fetch every page of a CMR-STAC search by following the response's own
    `links[rel="next"]` cursor, instead of re-deriving a date cursor from the
    last item's timestamp.

    The date-advance scheme this replaces (HLS_CMR_STAC used to re-query
    starting at `items[-1].date + 1`) silently drops granules whenever a
    single day's results span a 100-item page boundary: advancing to the
    next day skips whatever sat past item 100 in the day still in progress,
    and nothing checks whether more results existed. It reproduces
    deterministically -- the page advance is deterministic, so re-running the
    same query truncates the same way every time. CMR's own cursor has no
    such blind spot: following it until it stops, then checking the count
    against `context.matched`, catches exactly this.

    Stops when a page comes back without a `next` link or empty (all results
    collected) or when `lim` results have been collected (the caller's own
    ceiling, not a page boundary -- not checked against `matched`, but always
    reported, since it drops real granules). Raises if pagination ran out on
    its own before matching `context.matched`, since that gap is the
    truncation bug this replaces, not a transient error. Every page goes
    through _get_cmr_stac_page, so a CMR error page can no longer pass for
    that natural end.
    """
    items = []
    matched = None
    next_url = url
    while next_url is not None:
        if debug:
            print(next_url)
        resp = _get_cmr_stac_page(next_url, coll_key)
        feats = resp['features']
        if matched is None:
            matched = resp.get('context', {}).get('matched')
        items.extend(feats)
        if not feats:
            break
        if len(items) >= lim:
            if matched is not None and len(items) < matched:
                print('   WARNING: {}: stopping at lim={}, {} more matched '
                      'result(s) exist and are being dropped.'.format(
                          coll_key, lim, matched - len(items)))
            return items
        next_url = next(
            (l['href'] for l in resp.get('links', []) if l.get('rel') == 'next'),
            None)
    if matched is not None and len(items) != matched:
        raise RuntimeError(
            'CMR-STAC pagination for {} fetched {} item(s) but the search '
            'reports context.matched={} -- pagination stopped (no more '
            '`next` link) before collecting everything the search itself '
            'says exists.'.format(coll_key, len(items), matched))
    return items


def _repair_bandless(items, base_query, coll_key, debug=False):
    """Restore band assets to any item CMR returned without them.

    See the call site for why a CMR query can return a granule stripped down to
    its `metadata` asset. Two repairs, cheapest first:

    1. Re-query the granule's own day. This fixes the case where the omission
       tracks how much the query matched -- the same id comes back complete
       from a narrower search.
    2. Rebuild the assets from the granule's CMR UMM record. Needed because the
       omission is not always query-dependent: on 2026-07-29 every S30 granule
       in the region was metadata-only under a day search, a single-item GET,
       and the full-range search alike, while the UMM record listed all 18
       band urls. That is CMR-STAC's asset expansion failing, not missing data.

    Only ever adds assets. A granule that neither repair can complete is left
    exactly as it was, and dropped downstream as before.
    """
    bad = [i for i, it in enumerate(items) if not _has_band_assets(it, coll_key)]
    if not bad:
        return items
    if debug:
        print('Repairing {} {} granule(s) returned without band assets.'.format(
            len(bad), coll_key))
    for i in bad:
        it = items[i]
        gid = it.get('id', '')
        day = it.get('properties', {}).get('datetime', '')[:10]
        if day:
            lo = str(datetime.strptime(day, '%Y-%m-%d').date() - timedelta(days=1))
            hi = str(datetime.strptime(day, '%Y-%m-%d').date() + timedelta(days=1))
            q = '{}&datetime={}T00:00:00Z/{}T00:00:00Z'.format(base_query, lo, hi)
            try:
                feats = r.get(q).json()['features']
            except Exception as exc:
                print('Warning: re-query failed for {}: {!r}'.format(gid, exc))
                feats = []
            for f in feats:
                if f.get('id') == gid and _has_band_assets(f, coll_key):
                    items[i] = f
                    if debug:
                        print('   re-query repaired {}'.format(gid))
                    break
        if _has_band_assets(items[i], coll_key):
            continue
        rebuilt = _assets_from_cmr_metadata(it, debug)
        if rebuilt:
            it = dict(it)
            it['assets'] = dict(it.get('assets', {}), **rebuilt)
            if _has_band_assets(it, coll_key):
                items[i] = it
                if debug:
                    print('   UMM metadata repaired {} ({} assets)'.format(
                        gid, len(rebuilt)))
    return items


def HLS_CMR_STAC(hls_data, bbox_latlon, lim=100, aws=False, debug=False):
    """
    Define and execute a url-query of LPCLOUD DAAC for the HLSS30 and HLSL30 products.
    
    Parameters
    ----------
    hls_data: dict
        A dictionary with a 'data_range' key that is a 1-d array or tuple of length=2 with a 
        start and end date of the search query, written as strings ('YYYY-MM-DD')
    bbox_latlong: array
        A 1-d array of length=4 that is the bounding box (min_x, min_y, max_x, max_y), in
        latitude/longitude format, of the search query
    lim: int
        The maximum number of results to be returned by the search query
    aws: bool
        Is the search being done from an AWS server (default is False; True currently not working)
    debug: bool
        If True, print the search query url(s) (default is false)
        
    Returns
    -------
    dict
        A dictionary with two keys, one for each collection, whose values are lists of the urls to each 
        feature result of the query. The features are uls of individual images, each of which is an 
        individual band, for indivudal dates, for each collection.
    """

    # define the base urls for each collection
    lp_search_s30 = 'https://cmr.earthdata.nasa.gov/stac/LPCLOUD/search?&collections=HLSS30.v2.0'
    lp_search_l30 = 'https://cmr.earthdata.nasa.gov/stac/LPCLOUD/search?&collections=HLSL30.v2.0'
    
    # create a string for the bounding box from the defined bounds
    bbox = f'{bbox_latlon[0]},{bbox_latlon[1]},{bbox_latlon[2]},{bbox_latlon[3]}'  
    
    # create a string for the date range from defined date range
    date_time = hls_data['date_range'][0] + 'T00:00:00Z' + '/' + hls_data['date_range'][1] + 'T00:00:00Z'  
    
    # add in a limit parameter to retrieve 100 items at a time (will perform multiple searches if necessary)
    search_query_s30 = f"{lp_search_s30}&limit=100"   
    search_query_l30 = f"{lp_search_l30}&limit=100" 
    
    # add the bbox string to query    
    search_query2_s30 = f"{search_query_s30}&bbox={bbox}"   
    search_query2_l30 = f"{search_query_l30}&bbox={bbox}" 
    
    # add date range to query that already includes bbox
    search_query3_s30 = f"{search_query2_s30}&datetime={date_time}"  
    search_query3_l30 = f"{search_query2_l30}&datetime={date_time}"

    # Page each collection independently by following CMR's own cursor
    # (`links[rel="next"]`) rather than re-deriving one from the last item's
    # date -- see _paginate_cmr_stac for why the old date-advance scheme lost
    # granules. `lim` still caps the total fetched per collection; it is no
    # longer what decides how many pages to ask for.
    s30_items = _paginate_cmr_stac(search_query3_s30, lim, 'HLSS30', debug)
    l30_items = _paginate_cmr_stac(search_query3_l30, lim, 'HLSL30', debug)

    # Repair granules CMR returned without their band assets. A broad search
    # can come back with `assets: {'metadata': ...}` only -- no B02/B03/.../
    # Fmask -- for a granule that a narrower search returns complete. It is
    # reproducible and depends on how much the query matched, not on paging or
    # `limit`: measured on one T13TDF granule, the same id is metadata-only at
    # matched=65 and matched=17, and full at matched=3 and matched=1.
    #
    # Nothing downstream notices. stackstac.stack() silently drops an item with
    # none of the requested assets, so build_xr's stack is simply short and the
    # date disappears from the pipeline's view -- measured as 134 items in and
    # 131 out for soap 2026, losing 2026-07-29, 08-03 and 08-08. The store had
    # already downloaded those dates when the records were intact, so the next
    # run saw the store holding dates the metadata "no longer" had, which is
    # the orphaned-date abort in hls_yr_download_zarr.
    #
    # Re-query each bandless granule over its own day and keep the better
    # record. Costs one small request per affected granule, which is normally
    # zero; a granule that is genuinely assetless (still being ingested) stays
    # bandless and is dropped as before.
    s30_items = _repair_bandless(s30_items, search_query2_s30, 'HLSS30', debug)
    l30_items = _repair_bandless(l30_items, search_query2_l30, 'HLSL30', debug)

    if aws:
        # change the query url to point to the AWS S3 bucket
        for stac in s30_items:
            for band in stac['assets']:
                stac['assets'][band]['href'] = stac['assets'][band]['href'].replace(
                    'https://lpdaac.earthdata.nasa.gov/lp-prod-protected', 
                    's3://lp-prod-protected')
                stac['assets'][band]['href'] = stac['assets'][band]['href'].replace(
                    'https://data.lpdaac.earthdatacloud.nasa.gov/lp-prod-protected', 
                    's3://lp-prod-protected')
                
        for stac in l30_items:
            for band in stac['assets']:
                stac['assets'][band]['href'] = stac['assets'][band]['href'].replace(
                    'https://lpdaac.earthdata.nasa.gov/lp-prod-protected', 
                    's3://lp-prod-protected')
                stac['assets'][band]['href'] = stac['assets'][band]['href'].replace(
                    'https://data.lpdaac.earthdatacloud.nasa.gov/lp-prod-protected', 
                    's3://lp-prod-protected')
    return {'S30': s30_items,
            'L30': l30_items}


def setup_netrc(creds, aws=False):
    """
    Ensure ~/.netrc carries an Earthdata (urs.earthdata.nasa.gov) entry for
    querying the LPCLOUD DAAC stac, appending one from `creds` only if absent
    (idempotent -- safe to call repeatedly and concurrently).
    Register at https://urs.earthdata.nasa.gov/
    Also see
    https://www.earthdata.nasa.gov/eosdis/science-system-description/eosdis-components/earthdata-login
    
    Parameters
    ----------
    creds: 1-d array (str)
        A length=2 array of two strings, the first being the username and the second being the password
        for an Earthdata account.
        
    aws: bool
        Is the srcipt being run on an AWS server? (default is False)
    
    Returns
    -------
    dict
        Dictionary with tempoary 'secretAccessKey', 'accessKeyId', and 'sessionToken' for the S3 bucket
    
    """
    urs = 'urs.earthdata.nasa.gov'
    netrc_path = os.path.expanduser('~/.netrc')

    # Is there already a usable urs.earthdata.nasa.gov entry?
    have_entry = False
    if os.path.exists(netrc_path):
        try:
            have_entry = netrc(netrc_path).authenticators(urs) is not None
        except (NetrcParseError, TypeError):
            have_entry = False

    # Only touch ~/.netrc if it's actually missing the entry. The previous
    # implementation fired three un-awaited `Popen(..., shell=True)` appends on
    # every call, so repeated runs duplicated `machine/login/password` lines and
    # raced each other; a synchronous, idempotent append fixes both.
    if not have_entry:
        if not creds or len(creds) < 2:
            raise ValueError(
                'No {} entry in {} and no creds=[username, password] provided'.format(
                    urs, netrc_path))
        with open(netrc_path, 'a') as fh:
            fh.write('\nmachine {} login {} password {}\n'.format(urs, creds[0], creds[1]))
        os.chmod(netrc_path, 0o600)

    if aws:
        return r.get('https://lpdaac.earthdata.nasa.gov/s3credentials').json()
    return ''

    
#: Accepted values of ``xy_coords`` (passed through to ``stackstac.stack``).
XY_COORDS = ('topleft', 'center')


def _check_center_labels(hls_stack, grid_transform):
    """Raise unless ``hls_stack``'s x/y labels are pixel centres of ``grid_transform``'s grid.

    This is the arithmetic ``rio.transform()`` does: it takes ``x[0] - res/2`` as the
    left edge, so the labels must sit at ``edge + res/2`` (mod ``res``) for any
    transform derived from them -- ``shp2mask``, ``rio.to_raster``, ``reproject_match``
    -- to land on the data. Checked modulo the resolution so it holds for any extent,
    including an S30/L30 concat whose two grids differ in extent but share the lattice.
    """
    res_x, res_y = grid_transform.a, grid_transform.e
    for dim, origin, res in (('x', grid_transform.c, res_x), ('y', grid_transform.f, res_y)):
        off = np.mod(hls_stack[dim].values - (origin + res / 2), abs(res))
        ok = np.isclose(off, 0, atol=1e-6) | np.isclose(off, abs(res), atol=1e-6)
        if not ok.all():
            raise RuntimeError(
                f"xy_coords='center' but the {dim} labels are not pixel centres of the stackstac "
                f"grid (first label {hls_stack[dim].values[0]}, grid origin {origin}, res {res}). "
                "The stackstac coordinate convention has drifted; rio.transform() on this stack "
                "would be off by a fraction of a pixel.")


def build_xr(stac_dict, lut=lut, bbox=None, stack_chunks=(3660, 3660), proj_epsg=32613, bands=needed_bands,
             xy_coords='topleft'):
    """
    Build an xarray.DataSet from a list of urls for individual HLS images using stackstac.
    
    Parameters
    ----------
    stac_dict: dict
        A dictionary with two keys, one for each collection, whose values are lists of the urls to each 
        feature result of the query. The features are uls of individual images, each of which is an 
        individual band, for indivudal dates, for each collection. (output from HLS_CMR_STAC)
        
    lut: dict
        A dictionary that maps all the HLS bands to common names used for subsequent band mapping.
        (default is the 'lut' dictionary defined above)
    
    bbox: tuple, optional (passed to stackstac.stack)
        Output spatial bounding-box, as a tuple of (min_x, min_y, max_x, max_y). This defines the (west, south,
        east, north) rectangle the output array will cover. Values must be in the same coordinate reference system
        as epsg.
        If None (default), the bounding box of all the input items is automatically used. So in most cases, you can
        leave bounds as None. You’d only need to set it when you want to use a custom bounding box.
        When bounds is given, any assets that don’t overlap those bounds are dropped. (see stackstack.stack 
        docs for more information)
    
    stack_chunks: tuple, optional (passed to stackstac.stack)
        The chunksize to use for the Dask array. Default: 1024. Picking a good chunksize will have significant 
        effects on performance! (see stackstack.stack docs for more information)
        
    proj_espg: int
        Reproject into this coordinate reference system, as given by an EPSG code. If None, uses whatever 
        CRS is set on all the items. In this case, all Items/Assets must have the proj:epsg field, 
        and it must be the same value for all of them. (default is for UTM Zone 13)

    xy_coords: {'topleft', 'center'}, optional (passed to stackstac.stack)
        What the ``x``/``y`` coordinate labels mark on each 30 m pixel.

        ``'topleft'`` (default) labels each pixel by its top-left corner -- stackstac's own
        default, and what this function has always returned. rioxarray reads labels as
        pixel **centres**, so ``.rio.transform()`` on such a stack is half a pixel (15 m W,
        15 m N) off the data. Anything that rasterizes or georeferences through it is shifted:
        ``masks.shp2mask(transform=ds.rio.transform())`` selects pixels whose centres are
        within the buffer of point + (15 m E, 15 m S), and ``rio.to_raster`` /
        ``rio.reproject_match`` place the data 15 m W and 15 m N of the ground. It stays the
        default because py_hls_nrt's native zarr stores are corner-labelled on disk and are
        appended to and healed through this function; mixing conventions in one store gives
        0-pixel or double-size arrays.

        ``'center'`` labels each pixel by its centre, so ``.rio.transform()`` is the true
        grid. **Use it for any plot-footprint extraction** (``shp2mask``) or any output written
        through rioxarray. The returned stack is checked to be centre-labelled (raises
        ``RuntimeError`` if the convention ever drifts). Pixel values are identical in both
        modes; only the labels differ (centre = corner + (15, -15) m).

    Returns
    -------
    xarray.Dataset
        xarray.DataSetof all the STAC items, reprojected to the same grid and stacked by time. The DataSet’s 
        dimensions will be ("time", "band", "y", "x"). It’s backed by a lazy Dask array, so you can manipulate it
        without touching any data. By default, datset is chunked on the 'time' dimension.
    
    """
    if xy_coords not in XY_COORDS:
        raise ValueError(f"xy_coords must be one of {XY_COORDS}, got {xy_coords!r}")
    # stackstac's grid transform (true pixel edges), kept before to_dataset() drops the attrs
    grid_transform = None
    try:
        # create the initial xarray.DataArray
        s30_stack = stackstac.stack(stac_dict['S30'], epsg=proj_epsg, resolution=30,
                                    assets=[i for i in lut['HLSS30'] if lut['HLSS30'][i] in bands],
                                    bounds=bbox,
                                    chunksize=stack_chunks,
                                    xy_coords=xy_coords)
        grid_transform = s30_stack.attrs.get('transform')
        # rename the bands using the look-up table dictionary
        s30_stack['band'] = [lut['HLSS30'][b] for b in s30_stack['band'].values]
        # get the datetime from the timestamp
        s30_stack['time'] = [datetime.fromtimestamp(t) for t in s30_stack.time.astype('int').values//1000000000]
        # convert datetime to date format
        s30_stack['time'] = s30_stack['time'].dt.date
        # convert to xarray.DataSet on the band dimension, thereby creating variables for each band
        s30_stack = s30_stack.to_dataset(dim='band').reset_coords(['end_datetime', 'start_datetime'], drop=True)
        
    except ValueError:
        # warn of ValueError, typically caused by no S30 image urls
        print('Warning: ValueError in S30 stacking.')
        # create an empty variable for merging
        s30_stack = None
    try:
        # create the initial xarray.DataArray
        l30_stack = stackstac.stack(stac_dict['L30'], epsg=proj_epsg, resolution=30, 
                                    assets=[i for i in lut['HLSL30'] if lut['HLSL30'][i] in needed_bands],
                                    bounds=bbox,
                                    chunksize=stack_chunks,
                                    xy_coords=xy_coords)
        grid_transform = grid_transform or l30_stack.attrs.get('transform')
        # rename the bands using the look-up table dictionary
        l30_stack['band'] = [lut['HLSL30'][b] for b in l30_stack['band'].values]
        # get the datetime from the timestamp
        l30_stack['time'] = [datetime.fromtimestamp(t) for t in l30_stack.time.astype('int').values//1000000000]
        # convert datetime to date format
        l30_stack['time'] = l30_stack['time'].dt.date
        # convert to xarray.DataSet on the band dimension, thereby creating variables for each band
        l30_stack = l30_stack.to_dataset(dim='band').reset_coords(['end_datetime', 'start_datetime'], drop=True)
    except ValueError:
        # warn of ValueError, typically caused by no L30 image urls
        print('Warning: ValueError in L30 stacking.')
        # create an empty variable for merging
        l30_stack = None
    if s30_stack is not None and l30_stack is not None:
        # stack the two datasets together on the time dimension
        hls_stack = xr.concat([s30_stack, l30_stack], dim='time')
    elif s30_stack is not None:
        # only pass the S30 dataset, L30 does not exist
        hls_stack = s30_stack
    elif l30_stack is not None:
        # only pass the L30 dataset, S30 does not exist
        hls_stack = l30_stack
    else:
        # notify that no L30 or S30 data were found
        print('No data found for date range')
    if xy_coords == 'center':
        if grid_transform is None:
            raise RuntimeError("xy_coords='center' but stackstac returned no 'transform' attr to "
                               "check the labels against")
        _check_center_labels(hls_stack, grid_transform)
    return hls_stack.chunk({'time': 1, 'y': -1, 'x': -1})


def get_hls(hls_data={}, bbox=[517617.2187, 4514729.5, 527253.4091, 4524372.5], transform_bbox=True,
            lut=lut, lim=100, aws=False, stack_chunks=(3660, 3660), proj_epsg=32613, bands=needed_bands, debug=False,
            xy_coords='topleft'):
    """Query LPCLOUD for HLS L30/S30 over ``bbox`` and return the lazy stack from :func:`build_xr`.

    ``xy_coords`` is passed straight through: keep the ``'topleft'`` default for
    py_hls_nrt's native stores, and pass ``'center'`` for plot-footprint extraction or
    anything written through rioxarray. See :func:`build_xr` for why.
    """
    # run functions
    transformer = Transformer.from_crs('epsg:' + str(proj_epsg), 'epsg:4326')
    if transform_bbox:
        bbox_lon, bbox_lat = transformer.transform(bbox[[0, 2]], bbox[[1, 3]])
        bbox_latlon = list(np.array(list(map(list, zip(bbox_lat, bbox_lon)))).flatten())
    else:
        bbox_latlon = bbox
    catalog = HLS_CMR_STAC(hls_data, bbox_latlon, lim, aws, debug)
    da  = build_xr(catalog, lut, bbox, stack_chunks, proj_epsg, bands, xy_coords=xy_coords)
    return da


def _cookie_env():
    """GDAL/curl cookie-handling env vars.

    Default: run curl's cookie engine in memory only -- GDAL_HTTP_COOKIEFILE=''
    turns the engine on without reading a file, and no GDAL_HTTP_COOKIEJAR means
    nothing is written back. The Earthdata (URS) auth-redirect cookie only has
    to survive within a single process, so this loses nothing in practice.

    Never default the jar to ~/cookies.txt: GDAL rewrites the jar on every
    curl-handle teardown (~once per COG), so on a shared HPC filesystem many
    concurrent Dask workers pointed at one jar in $HOME generate NFS
    silly-rename (.nfs*) files without bound -- observed as ~777k of them in a
    single home directory.

    A persistent jar is opt-in: set GDAL_HTTP_COOKIEFILE / GDAL_HTTP_COOKIEJAR
    (ideally to a per-process path under $TMPDIR, or override HLSSTACK_HTTP_
    CACHE_DIR) before calling setup_env() and they are passed through untouched.
    """
    cache_dir = os.environ.get('HLSSTACK_HTTP_CACHE_DIR')
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        jar = os.path.join(cache_dir, 'hlsstack_cookies_{}.txt'.format(os.getpid()))
        return {'GDAL_HTTP_COOKIEFILE': jar, 'GDAL_HTTP_COOKIEJAR': jar}

    env = {'GDAL_HTTP_COOKIEFILE': os.environ.get('GDAL_HTTP_COOKIEFILE', '')}
    jar = os.environ.get('GDAL_HTTP_COOKIEJAR')
    if jar:
        env['GDAL_HTTP_COOKIEJAR'] = jar
    return env


def setup_env(aws=False, creds=[]):
    #define gdalenv
    if aws:
        #import boto3
        #import rasterio as rio
        #from rasterio.session import AWSSession
        # set up creds
        s3_cred = setup_netrc(creds, aws=aws)
        env = dict(GDAL_HTTP_MAX_RETRY='5',
                   GDAL_HTTP_RETRY_DELAY='2',
                   GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR', 
                   #AWS_NO_SIGN_REQUEST='YES',
                   GDAL_MAX_RAW_BLOCK_CACHE_SIZE='200000000',
                   GDAL_SWATH_SIZE='200000000',
                   VSI_CURL_CACHE_SIZE='200000000',
                   CPL_VSIL_CURL_ALLOWED_EXTENSIONS='TIF',
                   GDAL_HTTP_UNSAFESSL='YES',
                   AWS_REGION='us-west-2',
                   AWS_SECRET_ACCESS_KEY=s3_cred['secretAccessKey'],
                   AWS_ACCESS_KEY_ID=s3_cred['accessKeyId'],
                   AWS_SESSION_TOKEN=s3_cred['sessionToken'],
                   AWS_REQUEST_PAYER='requester',
                   CURL_CA_BUNDLE=certifi.where(),
                   **_cookie_env())
        #session = boto3.Session(aws_access_key_id=s3_cred['accessKeyId'], 
        #                aws_secret_access_key=s3_cred['secretAccessKey'],
        #                aws_session_token=s3_cred['sessionToken'],
        #                region_name='us-west-2')
        
        #rio_env = rio.Env(AWSSession(session),
        #          GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR',
        #          GDAL_HTTP_COOKIEFILE=os.path.expanduser('~/cookies.txt'),
        #          GDAL_HTTP_COOKIEJAR=os.path.expanduser('~/cookies.txt'))
        #rio_env.__enter__()
        
    else:
        env = dict(GDAL_HTTP_MAX_RETRY='5',
                   GDAL_HTTP_RETRY_DELAY='2',
                   GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR', 
                   AWS_NO_SIGN_REQUEST='YES',
                   GDAL_MAX_RAW_BLOCK_CACHE_SIZE='200000000',
                   GDAL_SWATH_SIZE='200000000',
                   VSI_CURL_CACHE_SIZE='200000000',
                   CURL_CA_BUNDLE=certifi.where(),
                   **_cookie_env())

    os.environ.update(env)
    
