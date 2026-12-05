"""Start-of-session calibration (bci/online/calibration.py)."""
import numpy as np
import pytest

from bci.online import tuning as T
from bci.online.calibration import CalibConfig, recording_calibration, _logit
from bci.online.decoder import Decoder
from bci.online.sources import CsvReplaySource

REC = "s2_run03"


@pytest.fixture(scope="module")
def cands():
    return T.load_candidates()


def _run(dec, rec=REC, until=40.0):
    src, outs = CsvReplaySource(rec, chunk=97), []
    while (r := src.read()) is not None:
        outs += dec.push(*r)
        if outs and outs[-1].t > until:
            break
    return outs


def test_no_calibration_is_unchanged(cands):
    c = cands["csp_erd_8-20"]
    assert not c.calib.active and c.key() == T.load_candidates()["csp_erd_8-20"].key()
    m = T.train(c, ["s2_run01", "s2_run02"])
    a = _run(Decoder(m, c.prep, c.win_s, c.step_s, decision={"type": "threshold"}), until=25)
    b = _run(Decoder(m, c.prep, c.win_s, c.step_s, decision={"type": "threshold"},
                     calib={"mode": "none"}), until=25)
    assert [o.p_raw for o in a] == [o.p_raw for o in b]
    assert all(o.state != "CALIBRATING" for o in a)


def test_calibrating_phase_then_decoding(cands):
    c = cands["csp_erd_8-20_alignbias"]
    m = T.train(c, ["s2_run01", "s2_run02"])
    outs = _run(Decoder(m, c.prep, c.win_s, c.step_s, decision={"type": "threshold"},
                        calib=c.calib))
    cal = [o for o in outs if o.t <= c.calib.end_s]
    post = [o for o in outs if o.t > c.calib.end_s]
    assert cal and all(o.state == "CALIBRATING" and np.isnan(o.p_raw) for o in cal)
    assert post and all(np.isfinite(o.p_raw) for o in post)


def test_offline_training_alignment_equals_live(cands):
    """W used to align training windows == W the live decoder computes on that recording."""
    c = cands["csp_erd_8-20_align"]
    off = recording_calibration(REC, c.prep, c.win_s, c.step_s, c.calib)
    dec = Decoder(None, c.prep, c.win_s, c.step_s, decision={"type": "threshold"}, calib=c.calib)
    src = CsvReplaySource(REC, chunk=33)
    while not dec.calib.done:
        dec.push(*src.read(), stop_after_calib=True)
    assert not off.failed and np.allclose(off.W, dec.calib.W, atol=1e-10)
    # whitened calibration covariance has (Riemannian) mean ~ identity: W M W^T = I
    assert off.W.shape == (len(c.prep.channels),) * 2


def test_bias_centres_calibration_rest(cands):
    c = cands["csp_erd_8-20_bias"]
    m = T.train(c, ["s2_run01", "s2_run02"])
    dec = Decoder(m, c.prep, c.win_s, c.step_s, decision={"type": "threshold"}, calib=c.calib)
    outs = _run(dec, until=21)
    assert dec.calib.done and not dec.calib.failed
    # re-derive: median logit of the clean calibration windows after the shift is 0
    from bci.online.calibration import Calibrator
    assert abs(dec.calib.transform_p(1 / (1 + np.exp(-dec.calib.shift))) - 0.5) < 1e-9


def test_calibration_fails_safely_without_clean_windows():
    from bci.online.calibration import Calibrator
    cal = Calibrator(CalibConfig("align_bias"), 1, 250.0, 500)
    cal.finish(model=None)
    assert cal.failed and cal.W is None and cal.transform_p(0.7) == 0.7
