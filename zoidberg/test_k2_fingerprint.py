"""Regenerable fingerprint of the K2 matrices (T-124, replaces the binary
``k2_reference.npz``).

The analytic K2 tests in test_unstructured.py cannot see changes that keep
the scheme exact for quadratic densities (e.g. another least-squares weight
or stencil size of the reconstruction). This test pins the order-2 K2
matrices of the grids of the BOUT++/Hermes-3 MMS families
(``make_test_grid(family, 16, k2_refine=0, k2=True)``, bout_mms and
bout_mms_cyl_sheared) by 128 weighted sums: per matrix (k2_forward,
k2_backward) and analytic vectors v_a over the legs, u_a over the rows
(a = 0, 1), the rows are split into 16 contiguous chunks and
``F[a][chunk] = sum_{r in chunk} u_a[r] (D v_a)_r``. Tolerance (fixed
before the reference was computed): ``|F - F_ref| <= 1e-12 S`` with
``S = sum_{r in chunk} |u_a[r]| (|D| |v_a|)_r``. Exact: the matrix shape
(rows, legs) and the number of significant entries (``|w| > 1e-12`` of the
row's largest ``|w|``; round-off residues of cancelling entries, ``|w| <~
1e-16`` of the row maximum, come and go with round-off and are not counted).
Being a projection on 128 numbers, the fingerprint has a null space: a
change orthogonal to all its vectors (and to the analytic tests'
quadratics) passes unnoticed.

Regenerate with::

    OMP_NUM_THREADS=1 python -m zoidberg.test_k2_fingerprint

which prints the ``REFERENCE`` literal to paste below. The reference must
only be regenerated for a deliberate change of the K2 matrices (scheme,
numbering, test-grid families); give the reason in the commit message.
"""

import numpy as np

from . import unstructured as us

FAMILIES = ("bout_mms", "bout_mms_cyl_sheared")
N = 16
CHUNKS = 16
TOL = 1e-12


def fingerprint(family):
    """(fingerprint, scale) of the K2 matrices of a family grid; the
    fingerprint has ``shape_<name>`` = [rows, legs, significant entries]
    (compared exactly)."""
    from scipy.sparse import csr_matrix

    _, data, stats = us.make_test_grid(family, N, k2_refine=0, k2=True)
    assert stats["k2"]["order"] == 2 and stats["k2"]["refine"] == 0
    nc = int(data["total_cells"])
    out, scale = {}, {}
    for name in ("forward", "backward"):
        nl = int(data[f"n_{name}_legs"])
        D = csr_matrix(
            (
                data[f"k2_{name}_weights"],
                data[f"k2_{name}_columns"],
                data[f"k2_{name}_rows"],
            ),
            shape=(nc, nl),
        )
        absw = np.abs(D.data)
        rowmax = np.zeros(nc)
        nonempty = np.diff(D.indptr) > 0
        rowmax[nonempty] = np.maximum.reduceat(absw, D.indptr[:-1][nonempty])
        rowof = np.repeat(np.arange(nc), np.diff(D.indptr))
        significant = int(np.sum(absw > 1e-12 * rowmax[rowof]))
        out[f"shape_{name}"] = [nc, nl, significant]
        chunks = np.array_split(np.arange(nc), CHUNKS)
        for a in (0, 1):
            v = np.cos(0.7 * (a + 1) * np.arange(nl) + 0.3 * a)
            u = np.sin(1.3 * (a + 1) * np.arange(nc) + 0.1)
            t = u * (D @ v)
            s = np.abs(u) * (abs(D) @ np.abs(v))
            out[f"{name}{a}"] = [float(t[c].sum()) for c in chunks]
            scale[f"{name}{a}"] = [float(s[c].sum()) for c in chunks]
    return out, scale


# fmt: off
# Provenance (hand-written; update it with every regeneration): the commit
# whose K2 code produced this literal, with python -m zoidberg.test_k2_fingerprint:
# zoidberg d41dfb7 (regenerated at 327e57d+: identical text)
REFERENCE = {
    'bout_mms': {
        'shape_forward': [
            2048, 2048, 77968,
        ],
        'forward0': [
            5.486913989268604, 3.3236238887683616, -2.6089386957914966,
            -0.6198554470853432, 7.715691049435984, 8.64849198961473,
            -7.924831966480012, -3.3838788440873353, 8.334696747594863,
            4.594214849218156, -6.112363583131755, -7.460203724061783,
            1.391687237416134, 5.231043529898464, -0.42277969733458587,
            -5.164911184737056,
        ],
        'forward1': [
            5.193618234811527, -3.7240916256219663, 3.9500263117920147,
            1.3428765821882522, -3.524035734803987, 1.4007803905542078,
            -0.9337011615065696, 3.864343953787082, -3.5463629779653023,
            2.7160962541384954, -4.309034888339381, 4.21589333782819,
            -4.351447059774042, 1.3970097126386216, 1.8494065665921573,
            1.175107472388544,
        ],
        'shape_backward': [
            2048, 2048, 78000,
        ],
        'backward0': [
            4.836417348982058, 1.570793683553164, -0.1479489793706925,
            -3.9640374258997975, 7.302846445776792, 2.5731842935448874,
            -5.751367100020456, -4.917242229892812, 2.915282885440525,
            8.259730321737761, -2.2094150534576267, -8.754673524299545,
            -1.1073732303087205, 7.817003938397756, -4.568123935628288,
            -9.460121710129417,
        ],
        'backward1': [
            3.3798740531876046, -4.388686907327024, 3.7243227550896676,
            -3.0003368649836424, 3.7767727851147743, -4.737423677071886,
            2.7330137914610573, -1.544191962634256, 0.7093248336265185,
            1.8454267702485474, 1.5121627138642935, -0.6104253353563953,
            -1.2786517334184304, 3.0413984735465336, 1.0296658801892418,
            4.500026478483956,
        ],
    },
    'bout_mms_cyl_sheared': {
        'shape_forward': [
            4352, 4352, 172784,
        ],
        'forward0': [
            2.238395081005501, -4.269431610556526, 8.923088167529095,
            0.015516288937581946, -0.5082477865728348, -7.184486461716554,
            -0.4732368356204062, 5.202688500796795, -0.14562514716384634,
            7.437994916037821, 2.611468693442161, 2.798203617782507,
            -14.644878147810939, -1.5683874881255604, 5.842983868140937,
            2.803151047693768,
        ],
        'forward1': [
            3.6936932414843806, 1.292555244500873, 4.894293795061224,
            10.225129826078666, 5.033324806587997, -1.0675009929805173,
            3.1551351226796864, -0.29981275460060974, 0.3711057322225839,
            5.716591609880215, -4.511630711940716, -5.957840905644206,
            0.5261222608075886, -3.1377724647560976, 6.09206521226616,
            1.0656707559227174,
        ],
        'shape_backward': [
            4352, 4352, 172416,
        ],
        'backward0': [
            -0.3336387925883826, 9.004017988126208, -4.3113538696840195,
            5.668288081389344, 7.449684588838128, 5.51095973541495,
            -0.15332735620709936, 4.118937883090194, 0.6533750870608307,
            -12.389964273419807, -2.29411454033035, -1.9215726918832114,
            5.140835807652044, -1.8950359632089389, -2.316437624666616,
            -7.90853766773444,
        ],
        'backward1': [
            1.3620587866462794, -0.13655527003072354, -2.3958571197031473,
            -3.226214816556955, 3.0321101020123615, -1.3775367697125522,
            -6.173274748807133, -1.3824813045520687, -1.8145939048338922,
            3.254640553717026, -0.40150322419060025, -6.010818434238368,
            7.977072037331127, 4.1697648745617295, 1.0723698635497523,
            -1.8946955211044196,
        ],
    },
}
# fmt: on


def test_k2_fingerprint():
    for family in FAMILIES:
        ref = REFERENCE[family]
        fp, scale = fingerprint(family)
        assert set(fp) == set(ref), family
        for key, values in fp.items():
            if key.startswith("shape_"):
                assert values == ref[key], (family, key)
                continue
            err = np.abs(np.array(values) - np.array(ref[key]))
            tol = TOL * np.array(scale[key])
            assert np.all(err <= tol), (family, key, err.max(), tol.min())


if __name__ == "__main__":
    ref = {}
    for family in FAMILIES:
        ref[family], _ = fingerprint(family)
    lines = ["REFERENCE = {"]
    for family, d in ref.items():
        lines.append(f"    {family!r}: {{")
        for key, values in d.items():
            lines.append(f"        {key!r}: [")
            for i in range(0, len(values), 3):
                lines.append(
                    "            " + " ".join(f"{x!r}," for x in values[i : i + 3])
                )
            lines.append("        ],")
        lines.append("    },")
    lines.append("}")
    print("\n".join(lines))
