"""Picked 2D peaks that are artifacts of a far stronger peak, on made-up maps."""
import numpy as np

from reactionnmr import map_artifacts
from reactionnmr.store import Store

PROTON = np.linspace(12., -1., 1024)    # F2 of a made-up HSQC
CARBON = np.linspace(170., -10., 1024)  # F1


def _put(z, f2, f1, height, f2_axis=PROTON, f1_axis=CARBON):
    i, j = int(np.argmin(abs(f1_axis - f1))), int(np.argmin(abs(f2_axis - f2)))
    z[i - 2:i + 3, j - 2:j + 3] += height * np.outer(np.exp(-np.arange(-2, 3) ** 2), np.exp(-np.arange(-2, 3) ** 2))
    return float(f2_axis[j]), float(f1_axis[i])


def _hsqc():
    """A solvent-like peak (2.10 / 21.6) with flanks, F2 copies (beside it, and a pair far along F1) and an alias pair;
    a second strong peak (3.00 / 38.0) with a t1 ridge; real weak cross-peaks, one at the solvent's own 1H shift."""
    rng = np.random.default_rng(1)
    z = rng.normal(0., 1., (len(CARBON), len(PROTON)))
    made = {
        "solvent": (2.10, 21.6, 10000.), "flank above": (2.10, 22.3, 300.), "flank below": (2.10, 20.9, -300.),
        "copy": (2.60, 21.6, 120.), "far copy": (2.60, 95.0, -50.), "far copy pair": (1.60, 95.0, -50.),
        "alias": (2.14, 164.0, -60.), "second": (3.00, 38.0, 9000.),
        "real": (7.26, 128.0, 40.), "real twin": (7.76, 128.0, 40.), "real near": (2.35, 30.0, 300.),
        "real same 1H": (2.10, 45.0, -150.),
    }
    places = {name: _put(z, f2, f1, height) for name, (f2, f1, height) in made.items()}
    places["alias mirror"] = _put(z, places["alias"][0], CARBON.min() + CARBON.max() - places["alias"][1], -60.)
    column = int(np.argmin(abs(PROTON - 3.00)))
    z[:, column] += rng.normal(0., 40., len(CARBON))   # t1 noise along F1 through the second peak
    i = int(np.argmin(abs(CARBON - 120.)))
    z[i, column] = 150.
    places["on ridge"] = (float(PROTON[column]), float(CARBON[i]))
    picked = [{"id": name, "positions": list(place), "intensity": float(z[np.argmin(abs(CARBON - place[1])), np.argmin(abs(PROTON - place[0]))]),
               "magnitude": float(abs(z[np.argmin(abs(CARBON - place[1])), np.argmin(abs(PROTON - place[0]))]))}
              for name, place in places.items() if name not in ("far copy pair", "alias mirror")]
    return [PROTON, CARBON], z, picked


def test_without_the_map_only_picked_flank_pairs_and_copies_beside_their_peak_are_found():
    _, _, picked = _hsqc()
    found = {item["peak_id"]: item["kind"] for item in map_artifacts.artifacts(picked, kind="HSQC")}
    assert found == {"flank above": "F1 flank", "flank below": "F1 flank", "copy": "F2 copy"}
    alone = [peak for peak in picked if peak["id"] != "flank below"]   # a flank without its partner of opposite sign
    assert "flank above" not in {item["peak_id"] for item in map_artifacts.artifacts(alone, kind="HSQC")}
    # a peak reported at the carbon shift it was folded from is read at its place in the map
    folded = [dict(peak, positions=[peak["positions"][0], peak["positions"][1] + 180.], picked_positions=peak["positions"])
              if peak["id"] == "copy" else peak for peak in picked]
    (copy,) = [item for item in map_artifacts.artifacts(folded, kind="HSQC") if item["peak_id"] == "copy"]
    assert copy["kind"] == "F2 copy" and copy["position"] == next(peak["positions"] for peak in picked if peak["id"] == "copy")


def test_where_the_signs_cannot_be_read_a_flank_pair_needs_no_opposite_sign(tmp_path):
    axes, z, picked = _hsqc()
    unsigned = [dict(peak, intensity=abs(peak["intensity"])) for peak in picked]   # as a magnitude map stores them
    assert not {"flank above", "flank below"} & {item["peak_id"] for item in map_artifacts.artifacts(unsigned, kind="HSQC")}
    found = {item["peak_id"]: item["kind"] for item in map_artifacts.artifacts(unsigned, kind="HSQC", signed=False)}
    assert found["flank above"] == found["flank below"] == "F1 flank"
    found = {item["peak_id"]: item["kind"] for item in map_artifacts.artifacts(unsigned, kind="HSQC", axes=axes, data=np.abs(z), signed=False)}
    assert found["flank above"] == found["flank below"] == "F1 flank" and "real near" not in found and "real same 1H" not in found
    with Store(tmp_path / "made-up") as store:   # a saved scan says whether its signs can be read
        store.put("spectral-screen", {"scans": [{"experiment_id": "e1", "kind": "HSQC", "peaks": unsigned, "signs_usable": False}]})
        assert {"flank above", "flank below"} <= {item["peak_id"] for item in map_artifacts.map_artifacts_of(store, "e1")}


def test_a_peak_is_never_an_artifact_of_a_weaker_or_comparable_peak_nor_is_a_chemist_s_own_peak():
    peaks = [{"id": "a", "positions": [2.10, 21.6], "intensity": 100., "magnitude": 100.},
             {"id": "b", "positions": [2.60, 21.6], "intensity": 900., "magnitude": 900.},   # stronger than "a"
             {"id": "c", "positions": [1.60, 21.6], "intensity": 10., "magnitude": 10.}]     # a tenth of "a": not weak enough
    assert map_artifacts.artifacts(peaks, kind="HSQC") == []
    peaks[2].update(intensity=1., magnitude=1., by_chemist="mine")
    assert map_artifacts.artifacts(peaks, kind="HSQC") == []
    assert map_artifacts.artifacts(peaks, kind="HMBC") == []   # not a kind it reads


def test_a_cosy_cross_peak_on_a_strong_singlet_s_ridge_or_beside_its_diagonal_peak_is_found():
    axis = np.linspace(10., 0., 512)
    rng = np.random.default_rng(2)
    z = np.abs(rng.normal(0., 1., (512, 512)))
    real = _put(z, 7.70, 8.00, 50., axis, axis)
    _put(z, 8.00, 7.70, 50., axis, axis)
    solvent = _put(z, 2.96, 2.96, 1e6, axis, axis)
    copy = _put(z, 3.46, 2.96, 100., axis, axis)
    _put(z, 2.96, 3.46, 100., axis, axis)
    k = int(np.argmin(abs(axis - 2.96)))
    ridge = np.abs(rng.normal(0., 400., 512))
    z[k, :] += ridge
    z[:, k] += ridge
    z = (z + z.T) / 2   # symmetrised
    j = int(np.argmin(abs(axis - 7.70)))
    peaks = [{"id": "real", "positions": [real[1], real[0]], "intensity": 50., "magnitude": 50.},
             {"id": "ridge", "positions": [float(axis[j]), solvent[0]], "intensity": float(z[k, j]), "magnitude": float(z[k, j])},
             {"id": "copy", "positions": list(copy), "intensity": 100., "magnitude": 100.}]
    found = {item["peak_id"]: item for item in map_artifacts.artifacts(peaks, kind="COSY", axes=[axis, axis], data=z)}
    assert {name: item["kind"] for name, item in found.items()} == {"ridge": "t1 ridge", "copy": "F2 copy"}
    assert all(item["owner_peak_id"] is None and item["owner_position"] == [solvent[0], solvent[0]] for item in found.values())


def test_the_artifacts_of_a_saved_experiment_are_read_from_its_latest_screen(tmp_path):
    axes, z, picked = _hsqc()
    store = Store(tmp_path / "made-up")
    store.put("spectral-screen", {"scans": [{"experiment_id": "e1", "kind": "HSQC", "peaks": picked[:1]}]})   # an older screen
    store.put("spectral-screen", {"scans": [
        {"experiment_id": "e0", "kind": "1H", "peaks": []},
        {"experiment_id": "e1", "kind": "HSQC", "peaks": picked, "provenance": {
            "data_hash": store.write_array(z.T), "axis_hashes": [store.write_array(axes[1]), store.write_array(axes[0])],
            "source_axis_order": ["13C", "1H"]}}]})   # stored with 13C along x
    found = map_artifacts.map_artifacts_of(store, "e1")
    assert found == map_artifacts.artifacts(picked, kind="HSQC", axes=axes, data=z) and len(found) == 6
    assert map_artifacts.map_artifacts_of(store, "e0") == [] and map_artifacts.map_artifacts_of(store, "missing") == []
    store.close()


def test_a_reaction_solvent_s_ladder_of_weak_copies_along_f2_is_found_and_a_real_cross_peak_beside_it_is_kept():
    def peak(name, f2, f1, magnitude):
        return {"id": name, "positions": [f2, f1], "intensity": magnitude, "magnitude": magnitude}
    picked = [peak("solvent", 2.92, 35.1, 1e5), peak("rung", 3.26, 35.5, 500.), peak("far rung", 3.79, 36.0, 300.),
              peak("real", 3.28, 50.6, 500.), peak("strong neighbour", 3.20, 35.4, 5000.)]
    flagged = {hit["peak_id"] for hit in map_artifacts.artifacts(picked, kind="HSQC")}
    assert flagged == {"rung", "far rung"}   # 1/200 and 1/333 of it at its 13C shift; the real one and a 1/20 one stay


def test_tops_and_heights_above_surroundings_at_once_match_the_filter_and_one_by_one():
    """``local_tops`` and ``above_surroundings_many`` give map_peaks the same maxima and numbers as the 3x3 maximum
    filter and ``above_surroundings`` called per maximum, edges included (2.4 s to 1.2 s on a crude's 2048 x 8192 HMBC)."""
    from scipy.ndimage import maximum_filter
    magnitude = np.abs(np.random.default_rng(3).standard_normal((60, 80)))
    magnitude[0, 5] = magnitude[59, 79] = 50.   # maxima at an edge and a corner
    tops = map_artifacts.local_tops(magnitude)
    assert np.array_equal(tops, magnitude == maximum_filter(magnitude, size=3))
    rows, columns = np.nonzero(tops)
    one_by_one = [map_artifacts.above_surroundings(magnitude, row, column) for row, column in zip(rows, columns)]
    assert map_artifacts.above_surroundings_many(magnitude, rows, columns).tolist() == one_by_one
