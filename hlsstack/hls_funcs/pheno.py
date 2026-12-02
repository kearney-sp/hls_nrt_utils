"""NDVI phenology metrics behind the CPER diet-quality crude-protein model.

``pheno_fq_metrics`` turns one calendar year of smoothed daily NDVI into the
season-position features the CP model predicts from (``CP_FEATURES``). It was
the nested ``pheno_fq_metrics_vectorized`` inside ``predict.pred_cp``; it lives
here so that other code (e.g. a training pipeline) can compute exactly the
features ``pred_cp`` computes at deployment, instead of keeping a copy.
``pred_cp`` calls it unchanged.

It is the vectorised form of ``pheno_fq_metrics`` in
``cper_hls_veg_models/diet_quality/pheno_metrics.py`` (the training code). Two
metrics differ from that loop by one day: ``NDVI_d30`` here is the change over
the 30 days ending on the day (training: ending the day before), and
``iNDVI_dry`` includes the day's own drying (training: up to the day before).
"""
import numpy as np

#: The features ``predict.pred_cp`` passes to the CP model, in order.
CP_FEATURES = ['NDVI', 'NDVI_d30', 'iNDVI', 't_SOS', 'iNDVI_dry']


def running_mean(x, N):
    cumsum = np.nancumsum(np.insert(x, 0, 0))
    return (cumsum[N:] - cumsum[:-N]) / float(N)


def pheno_fq_metrics(ndvi_ts_mean):
    """Phenology metrics of one year of daily NDVI, or None if they can't be computed.

    ``ndvi_ts_mean`` is a 1-D daily series starting 1 Jan (positions are DOY - 1:
    the baseline is positions 10:75, the green-up threshold 91:201). Returns a
    dict of daily arrays (``NDVI``, ``NDVI_d30``, ``iNDVI``, ``iNDVI_dry``,
    ``NDVI_rate``, ``iNDVI_dry_pct``, ``t_SOS``) and ``SOS_doy``, the 0-based
    position of the start of season. None when half the series is NaN, DOY
    11-75 has no value, or no start of season is found.
    """
    b = len(ndvi_ts_mean)

    if (np.sum(np.isnan(ndvi_ts_mean)) >= b * 0.5) or (np.sum(~np.isnan(ndvi_ts_mean[10:75])) == 0):
        return None

    try:
        ndvi_thresh1 = np.nanpercentile(ndvi_ts_mean[91:201], 40.0)
        date_thresh1 = next(x for x in np.where(ndvi_ts_mean > ndvi_thresh1)[0] if x > 30)

        dndvi_ts_mean = np.ones(b) * np.nan
        dndvi_ts_mean[25:] = running_mean(np.diff(ndvi_ts_mean), 25)

        mask = dndvi_ts_mean[:date_thresh1] > 0
        dndvi_thresh2 = np.nanpercentile(dndvi_ts_mean[:date_thresh1][mask], 35.0)
        sos = np.where(dndvi_ts_mean[:date_thresh1] < dndvi_thresh2)[0][-1]
        ndvi_base = np.nanmean(ndvi_ts_mean[10:75])

        # IGR: vectorized cumulative sum over rolling 30-day window
        ndvi_d1 = np.diff(ndvi_ts_mean, prepend=ndvi_ts_mean[0])
        # Use stride tricks for rolling sum instead of loop
        d1_cumsum = np.nancumsum(ndvi_d1)
        d1_cumsum_padded = np.concatenate([[0] * 30, d1_cumsum])
        ndvi_d1_cum30 = d1_cumsum_padded[30:] - d1_cumsum_padded[:b]
        ndvi_d1_cum30[np.isnan(ndvi_d1)] = np.nan

        # Vectorized integrated NDVI (replaces Python loop)
        ts_tmp = ndvi_ts_mean - ndvi_base
        ts_tmp_cumsum = np.nancumsum(ts_tmp)
        ndvi_int_ts = np.zeros(b)
        ndvi_int_ts[sos:] = ts_tmp_cumsum[sos:] - ts_tmp_cumsum[sos] + ts_tmp[sos]
        ndvi_int_ts[:sos] = 0.0

        # Rate of change
        ndvi_rate_ts = np.zeros(b)
        denom = np.arange(b) - sos + 1
        ndvi_rate_ts[sos:] = ndvi_int_ts[sos:] / denom[sos:]

        # Vectorized dry biomass (replaces Python loop)
        ndvi_max_running = np.maximum.accumulate(
            np.where(np.isnan(ndvi_ts_mean), -np.inf, ndvi_ts_mean)
        )
        ndvi_max_running[:sos] = np.nan

        decline = ndvi_d1 < 0
        ndvi_dry_ts = np.zeros(b)
        valid = decline & (ndvi_max_running > 0) & (np.arange(b) >= sos)
        ndvi_dry_ts[valid] = (
            -ndvi_d1[valid] / ndvi_max_running[valid]
        ) * ndvi_int_ts[valid]

        ndvi_int_dry_ts = np.nancumsum(ndvi_dry_ts)
        ndvi_int_dry_ts[:sos] = 0.0

        ndvi_int_dry_pct_ts = np.zeros(b)
        nonzero = ndvi_int_ts != 0
        ndvi_int_dry_pct_ts[nonzero] = ndvi_int_dry_ts[nonzero] / ndvi_int_ts[nonzero]

        t_sos = np.arange(b) - sos

        return {
            'NDVI': ndvi_ts_mean,
            'NDVI_d30': ndvi_d1_cum30,
            'iNDVI': ndvi_int_ts,
            'iNDVI_dry': ndvi_int_dry_ts,
            'NDVI_rate': ndvi_rate_ts,
            'iNDVI_dry_pct': ndvi_int_dry_pct_ts,
            'SOS_doy': sos,
            't_SOS': t_sos,
        }

    except Exception:
        return None
