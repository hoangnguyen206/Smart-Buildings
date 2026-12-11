"""Tạo notebook nộp Kaggle cho một phiên bản của policy `team`.

Notebook nộp không có Internet và không import được repo này, nên toàn bộ code policy được
chép vào notebook: mỗi file module một ô %%writefile (giáo viên đọc được code ngay trong
notebook). Các file được ghi vào gói `team_pkg/` trong /kaggle/working, import
`smart_buildings.baselines.X` đổi thành `team_pkg.X`.

    python notebooks/build_submission.py --version v1
    -> notebooks/submissions/submission_v1.ipynb

Trên Kaggle: New Notebook -> File -> Import Notebook (chọn file .ipynb này) -> Add Input:
cuộc thi neurips-2026-smart-buildings -> Settings: Internet OFF, Accelerator None ->
Save Version (Save & Run All) -> khi chạy xong, Submit to Competition.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
BASELINES = REPO / "smart_buildings" / "baselines"

# Thứ tự ghi file (gói tự chứa, chỉ cần numpy).
MODULES = [
    ("pid", "Organizer PIDPolicy (starter kit, Apache-2.0): nền của pid_water."),
    ("pid_plus", "Organizer PIDWaterResetPolicy = pid_water (starter kit, Apache-2.0)."),
    ("team_common", "Khung: StepContext + lớp nền TeamModule (cờ bật/tắt)."),
    ("team_supervisor", "Module 3 – lịch vận hành: dải mục tiêu, giờ PI, hạ đêm/cuối tuần, chế độ lạnh."),
    ("team_zone", "Module 1 – zone: damper + reheat; PI từng zone, dịch mục tiêu về mép rẻ."),
    ("team_plant", "Module 2 – AHU + nước nóng: giữ AHU làm mát 24 h, hỗ trợ giờ PI, gió cấp theo trung vị."),
    ("team_versions", "Bộ cờ của từng phiên bản (v0, v1, v2, ...)."),
    ("team_policy", "Khung ghép 3 module: supervisor.plan -> zone -> plant -> supervisor.finalize."),
]

# v3–v6: họ controller Wu / bài 4 (baselines/wu_family), chép nguyên văn, Apache-2.0.
WU_MODULES = [
    ("__init__", "Ghi nguồn họ Wu / bài 4."),
    ("wu_core", "Wu – CPU A alpha 0.75 (Daniel Wu, Apache-2.0): mô hình nhiệt RLS từng zone, bù trễ cảm biến, "
                "tìm điểm vận hành AHU, ensemble 2 MLP sửa sai số."),
    ("wu_weights", "Trọng số 2 MLP của Wu (nén base64)."),
    ("ctrl_w", "CtrlW (bài 4, MorS1337, Apache-2.0): trọng số nhiên liệu theo reward, nhả ngày lễ, bật sớm 2 h."),
    ("ctrl_w2", "CtrlW2 (bài 4): horizon preheat thích nghi."),
    ("ctrl_w4", "CtrlW4 (bài 4): nâng sàn đêm trước rạng sáng."),
    ("ctrl_w5", "CtrlW5 (bài 4): thả sàn đêm, nước nóng 336,3 K."),
    ("ctrl_x", "CtrlX v7 (bài 4): 13 cơ chế; tank hold tắt."),
    ("versions", "Lớp của nhóm cho v3 (WuPolicy), v4 (CtrlW5_278), v5 (CtrlXV7)."),
    ("own", "v6 (nhóm tự viết): RLS học thời gian làm ấm buổi sáng của từng nhóm AHU."),
]
WU_VERSIONS = {
    "v3": ("versions", "WuPolicy", None),
    "v4": ("versions", "CtrlW5_278", None),
    "v5": ("versions", "CtrlXV7", None),
    "v6": ("own", "CtrlXOwn", None),
}

# Hướng mới sau v6: họ Heat-Balance Dispatch (baselines/hbd), chép từ notebook Kaggle công khai.
HBD_MODULES = [
    ("__init__", "Ghi nguồn họ Heat-Balance Dispatch."),
    ("dispatch", "HeatBalanceDispatchPolicy (notebook công khai SmartBuildingbynmindui): mô hình cân bằng nhiệt "
                 "từng zone học online, chọn điểm vận hành AHU rẻ nhất, nhả zone trống theo bước nhiệt 70 W/người."),
    ("regime", "RegimeHBD / TunedPolicy (notebook công khai alifeofavibecoder): hai bộ hằng số ấm / lạnh "
               "tinh chỉnh bằng CMA-ES, chuyển ở −16 °C."),
    ("own_hbd", "HBDOwn (nhóm tự viết): cơ chế R — sàn \"còn kịp làm ấm\" sau quãng trống dài, "
                "tốc độ làm ấm học từ các buổi sáng đo được; mỗi cơ chế một cờ, tắt cờ = nền."),
]
HBD_VERSIONS = {
    "hbd": ("dispatch", "HeatBalanceDispatchPolicy"),
    "hbd_regime": ("regime", "TunedPolicy"),
    "hbd_own": ("own_hbd", "HBDOwn"),
}

# exp33+: bộ chọn nền theo khí hậu của nhóm (baselines/climate_select.py) trên hai nền tham khảo.
VIET_PY = ["blend", "objective_mpc", "planner_mpc", "night_chooser", "fine_grid", "holiday", "occupancy_detector",
           "cold_occ", "occ_gate", "gated_occ", "tuned_gated"]
VIET_DATA = ["policies/ext/cpu_b/policy.py", "policies/ext/cpu_b/round2/__init__.py",
             "policies/ext/cpu_b/round2/runtime.py", "policies/ext/cpu_b/member_0.npz",
             "policies/ext/cpu_b/member_1.npz", "results/tune/c1/t17_kwargs.json",
             "results/occupancy/gate/gate_all.json", "submission_kwargs.json", "LICENSE", "NOTICE", "SOURCE_COMMIT"]

LOAD_SELECT = '''\
# Nạp policy exp33/exp35: team_pkg.climate_select.ClimateSelect (chọn HBD hoặc Viet theo khí hậu; exp35 bật thêm D + G)
import sys
if "." not in sys.path:
    sys.path.insert(0, ".")
for name in [m for m in sys.modules if m.startswith("team_pkg")]:
    del sys.modules[name]
if %(flags)r:
    os.environ["CLIMATE_SELECT_PARAMS"] = %(flags)r   # ablation: {"force": "hbd"} / {"force": "viet"} / {"margin_K": ...}
else:
    os.environ.pop("CLIMATE_SELECT_PARAMS", None)
from team_pkg.climate_select import ClimateSelect as PolicyImpl
print("Phien ban %(version)s:", PolicyImpl.__name__)
'''

LOAD_TWIN = '''\
# Nạp policy exp36–exp40: team_pkg.own_twin.twin.ZoneTwin (nhóm tự viết toàn bộ, không dùng nền tham khảo)
import sys
if "." not in sys.path:
    sys.path.insert(0, ".")
for name in [m for m in sys.modules if m.startswith("team_pkg")]:
    del sys.modules[name]
if %(flags)r:
    os.environ["ZONE_TWIN_PARAMS"] = %(flags)r   # ablation: ghi đè tham số, ví dụ {"holiday_detect": false}
else:
    os.environ.pop("ZONE_TWIN_PARAMS", None)
from team_pkg.own_twin.twin import ZoneTwin as PolicyImpl
print("Phien ban %(version)s:", PolicyImpl.__name__)
'''

SETUP = '''\
# Tìm thư mục dữ liệu cuộc thi (chứa kaggle_evaluation) và đưa lên sys.path.
import os, sys, time
from pathlib import Path

SLUG = "neurips-2026-smart-buildings"
candidates = [f"/kaggle/input/competitions/{SLUG}/", f"/kaggle/input/{SLUG}/"]
COMPETITION_DATA_FOLDER = None
for _ in range(30):
    COMPETITION_DATA_FOLDER = next((c for c in candidates if Path(c, "kaggle_evaluation").is_dir()), None)
    if COMPETITION_DATA_FOLDER is None and Path("/kaggle/input").is_dir():
        found = sorted(p for p in list(Path("/kaggle/input").glob("*/kaggle_evaluation"))
                       + list(Path("/kaggle/input").glob("*/*/kaggle_evaluation")) if SLUG in str(p))
        if found:
            COMPETITION_DATA_FOLDER = str(found[0].parent) + "/"
    if COMPETITION_DATA_FOLDER:
        break
    time.sleep(10)
if COMPETITION_DATA_FOLDER is None:
    raise RuntimeError("Khong thay kaggle_evaluation: hay Add Input cuoc thi " + SLUG)
for p in (COMPETITION_DATA_FOLDER + "kaggle_evaluation", COMPETITION_DATA_FOLDER):
    if p not in sys.path:
        sys.path.insert(0, p)
print("Du lieu cuoc thi:", COMPETITION_DATA_FOLDER)
'''

MKDIR = '''\
# Gói chứa code policy (các ô %%writefile bên dưới ghi vào đây).
import os
os.makedirs("team_pkg", exist_ok=True)
open("team_pkg/__init__.py", "w").close()
'''

LOAD = '''\
# Nạp policy của nhóm, chọn phiên bản.
import importlib, sys
if "." not in sys.path:
    sys.path.insert(0, ".")
for name in [m for m in sys.modules if m.startswith("team_pkg")]:
    del sys.modules[name]
from team_pkg.team_policy import TeamPolicy

TeamPolicy.DEFAULT_VERSION = %(version)r
TeamPolicy.STRICT = False   # khi nộp: module ghi sai chỗ thì hoàn lại thay vì dừng
os.environ.pop("TEAM_VERSION", None)
if %(flags)r:
    os.environ["TEAM_FLAGS"] = %(flags)r   # thí nghiệm: ghi đè cờ của phiên bản
else:
    os.environ.pop("TEAM_FLAGS", None)
print("Phien ban:", TeamPolicy.DEFAULT_VERSION, "| TEAM_FLAGS:", os.environ.get("TEAM_FLAGS", ""))
'''

SERVE = '''\
# Phục vụ policy cho gateway của cuộc thi. Lớp bọc chỉ để không bao giờ gửi action sai:
# kẹp vào action_spec, thay NaN, đúng dtype/shape; nếu policy lỗi thì giữ action an toàn
# cho hết kịch bản đó (một lỗi không làm hỏng cả bài nộp).
import traceback
import numpy as np
from kaggle_evaluation import smart_buildings_inference_server


def _fix(values, shape, low, high, integer):
    a = np.asarray(values, dtype=np.float64)
    if a.shape != shape:
        raise ValueError(f"shape {a.shape} != {shape}")
    a = np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)
    if integer:
        return np.clip(np.rint(a), low, high).astype(np.int32)
    return np.clip(a, low, high).astype(np.float32)


class SubmissionPolicy(smart_buildings_inference_server.Policy):
    def __init__(self, building_meta_data, action_spec):
        super().__init__(building_meta_data, action_spec)
        c, d = action_spec["continuous_action"], action_spec["discrete_action"]
        self._c = (tuple(c.shape), np.asarray(c.low, float), np.asarray(c.high, float))
        self._d = (tuple(d.shape), np.asarray(d.low, float), np.asarray(d.high, float))
        self._safe = {"continuous_action": _fix(np.zeros(self._c[0]), *self._c, False),
                      "discrete_action": _fix(np.ones(self._d[0]), *self._d, True)}
        self._failures = 0
        self._impl = TeamPolicy(building_meta_data, action_spec)

    def get_action(self, obs):
        try:
            a = self._impl.get_action(obs)
            return {"continuous_action": _fix(a["continuous_action"], *self._c, False),
                    "discrete_action": _fix(a["discrete_action"], *self._d, True)}
        except Exception:
            self._failures += 1
            if self._failures == 1:
                traceback.print_exc()
                print("[submission] policy loi; giu action an toan den het kich ban", flush=True)
            return {k: v.copy() for k, v in self._safe.items()}


smart_buildings_inference_server.SmartBuildingsInferenceServer(SubmissionPolicy).run(
    competition_data_folder=COMPETITION_DATA_FOLDER,
)
'''


LOAD_WU = '''\
# Nạp policy phiên bản %(version)s: team_pkg.wu_family.%(module)s.%(cls)s
import sys
if "." not in sys.path:
    sys.path.insert(0, ".")
for name in [m for m in sys.modules if m.startswith("team_pkg")]:
    del sys.modules[name]
if %(flags)r:
    os.environ["WU_PARAMS"] = %(flags)r   # thí nghiệm: ghi đè PARAMS (JSON)
else:
    os.environ.pop("WU_PARAMS", None)
from team_pkg.wu_family.%(module)s import %(cls)s as PolicyImpl
print("Phien ban %(version)s:", PolicyImpl.__name__)
'''


LOAD_HBD = '''\
# Nạp policy %(version)s: team_pkg.hbd.%(module)s.%(cls)s
import sys
if "." not in sys.path:
    sys.path.insert(0, ".")
for name in [m for m in sys.modules if m.startswith("team_pkg")]:
    del sys.modules[name]
if %(flags)r:
    os.environ["HBD_OWN_PARAMS"] = %(flags)r   # ablation: ghi đè cờ của own_hbd (JSON)
else:
    os.environ.pop("HBD_OWN_PARAMS", None)
from team_pkg.hbd.%(module)s import %(cls)s as PolicyImpl
print("Phien ban %(version)s:", PolicyImpl.__name__)
'''


DESCRIPTION = {
    "v0": "Policy `team` với bộ cờ `v0` (mọi cờ tắt) = đúng pid_water của ban tổ chức: mốc so sánh.",
    "v1": "Policy `team` = pid_water + 3 module (supervisor / zone / plant), bộ cờ `v1` trong `team_versions.py`: "
          "PI từng zone + giữ AHU làm mát 24 h + hỗ trợ giờ PI. Viết lại các lớp _CoolingHoldPolicy → _ZonePIPolicy → "
          "_ZonePIEconFixPolicy của notebook *Probe ZT Best* (malyshevdanil, Apache-2.0).",
    "v2": "Policy `team`, bộ cờ `v2`: v1 + gió cấp theo trung vị nhu cầu, áp tĩnh tối thiểu, dịch mục tiêu 0,6 K về mép rẻ, "
          "hạ 2 K đêm / 6 K cuối tuần, chế độ lạnh thích nghi = toàn bộ *Probe ZT Best* (malyshevdanil, Apache-2.0), "
          "viết lại trong khung 3 module.",
    "v3": "Đổi nền sang bộ của Wu – *CPU A alpha 0.75* (Daniel Wu, Apache-2.0), bản đóng gói của repo "
          "MorS1337/sb26-stop-heating (Apache-2.0).",
    "v4": "CtrlW5-278 (paper *Stop Heating an Empty Building*, repo MorS1337/sb26-stop-heating, Apache-2.0): "
          "lớp giám sát CtrlW trên nền Wu + sàn đêm 278 K + nước nóng 336,3 K.",
    "v5": "CtrlX v7 (repo MorS1337/sb26-stop-heating, Apache-2.0), các tuỳ chọn tank hold tắt.",
    "hbd": "Hướng mới: bộ điều khiển Heat-Balance Dispatch viết từ phương trình của simulator "
           "(notebook Kaggle công khai *SmartBuildingbynmindui*), không dùng nền Wu/CtrlX.",
    "hbd_regime": "Heat-Balance Dispatch với hai bộ hằng số theo thời tiết, tinh chỉnh bằng CMA-ES "
                  "(notebook Kaggle công khai *alifeofavibecoder*).",
    "hbd_own": "Nền tham khảo thứ hai (Heat-Balance Dispatch, notebook công khai nmindui + alifeofavibecoder) "
               "+ cơ chế của nhóm trong `own_hbd.py`: sàn còn-kịp-làm-ấm sau quãng trống dài, tốc độ làm ấm "
               "học online từ các buổi sáng (chuyển ý tưởng exp27 của nhóm sang nền mới).",
    "climate_select": "exp33: bộ chọn nền theo khí hậu của nhóm. Bước đầu đọc nhiệt độ ngoài trời; dưới cận dưới "
                      "comfort − 4 K (≈ 17 °C) dùng Heat-Balance Dispatch (notebook công khai nmindui + "
                      "alifeofavibecoder, mạnh ở kịch bản cần sưởi), còn lại dùng *Read Between the Lines* "
                      "(Viet1004, Apache-2.0, trên cpu_b của Daniel Wu; mạnh ở khí hậu nóng). Hai nền giữ nguyên. "
                      "exp35 bật thêm 2 cơ chế nhóm tự viết: D chọn lại nền mỗi nửa đêm theo nhiệt độ ngoài trời "
                      "trung bình 48 h (cho các khung thời tiết đổi mùa giữa episode), G chuyển hẳn sang HBD nếu Viet "
                      "làm lệch nhiệt quá 0,5 K trong giờ có người (Viet hỏng ở toà tự sinh 0610).",
    "own_twin": "exp36: policy nhóm tự viết toàn bộ (ZoneTwin), không dùng code tham khảo. Mỗi vùng có một bản sao "
                "số nhỏ: mô hình nhiệt ARX bậc 2 dạng ẩn (không khí + khối nhiệt tường), khởi tạo từ diện tích sàn "
                "đọc trong zone_map và học online bằng RLS. Bản sao dùng để ước lượng nhiệt độ thật (cảm biến trễ một "
                "bước) và chọn điểm vận hành rẻ nhất cho từng AHU (nhiệt độ gió cấp, tỉ lệ hồi gió, áp suất, van gió "
                "và van sưởi lại từng vùng) theo đúng trọng số của hàm thưởng. Buổi sáng mỗi vùng đi theo một đường "
                "dốc nhiệt kết thúc lúc mở cửa, tốc độ dốc tự chỉnh theo độ trễ đo được; ngày nghỉ phát hiện từ cảm "
                "biến số người. exp37 bật thêm 3 cơ chế: Q (nhiệt nội bộ đèn/thiết bị theo giờ comfort + 70 W mỗi "
                "người đưa vào bản sao như một nguồn nhiệt, hết cú bật nhiệt lúc mở cửa), S (theo dõi người đến/rời "
                "từng vùng từ dấu vết 70 W trong sai số dự báo một bước của bản sao, nhả vùng đã đi hết người vào buổi "
                "chiều) và W (cuối tuần để nhà nguội hẳn thay vì sưởi giữ sàn 269 K). exp38 thêm S2 (một lần rời chỉ "
                "được gán khi vùng được chọn nổi bật gấp 2 lần mọi vùng còn lại, nhờ đó gán được cả khi nhiều người "
                "rời cùng lúc; bộ lọc nới hơn khi ngoài trời nóng vì nhả nhầm lúc làm mát rẻ) và M2 (sau nghỉ dài ở "
                "nơi rất lạnh, đường dốc làm ấm bắt đầu sớm hơn vì khối tường lạnh làm vùng ấm lên chậm hơn). Tắt "
                "từng cơ chế bằng --flags, ví dụ {\"depart_release\": false} hoặc {\"warm_gap_G\": 0}. exp39 (bản cuối) thêm F "
                "(lưới điều khiển mịn: gió cấp từng 1 K, hồi gió từng 0,1) và bỏ điều kiện 'vùng phải ghi nhận người đến' "
                "của S (bộ dò người đến buổi sáng sai nhiều, chặn mất lần rời thật; S2 đã đủ an toàn). exp40 thêm S4: "
                "sai số dự báo của bản sao có tự tương quan bậc 1 (nhiễu chậm che dấu vết người rời); khi bộ gán "
                "thường bỏ qua một sự kiện, thử lại một lần trên sai số đã làm trắng e_t − φ·e_{t−1} (φ từng vùng "
                "học online) với bộ lọc riêng chặt hơn.",
    "v6": "Cải tiến riêng của nhóm trên CtrlX v7: mỗi nhóm AHU học bằng RLS thời gian làm ấm buổi sáng "
          "(theo chênh nhiệt độ và nhiệt độ ngoài trời) để thay cổng khởi động muộn cố định 6 K của CtrlX.",
}


def _cell(kind: str, text: str) -> dict:
    lines = text.splitlines(keepends=True)
    cell = {"cell_type": kind, "metadata": {}, "source": lines}
    if kind == "code":
        cell.update(execution_count=None, outputs=[])
    return cell


def module_source(name: str) -> str:
    src = (BASELINES / f"{name}.py").read_text(encoding="utf-8")
    return src.replace("smart_buildings.baselines.", "team_pkg.")


def build(version: str, out: Path, flags: str = "", title: str = "") -> Path:
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO,
                            capture_output=True, text=True).stdout.strip()
    cells = [_cell("markdown", f"""\
# Smart Buildings – bài nộp phiên bản `{version}`

{DESCRIPTION.get(version, "")}
{f"**Thí nghiệm {title}** – trên nền `{version}`, ghi đè: `{flags}`" if title else ""}
Code từ repo hoangnguyen206/Smart-Buildings, nhánh `hoang`.

Chạy: Add Input cuộc thi, Internet OFF, rồi Save Version → Save & Run All; xong thì Submit.
"""), _cell("code", SETUP), _cell("code", MKDIR)]
    if version in WU_VERSIONS:
        module, cls, _ = WU_VERSIONS[version]
        cells.append(_cell("code", 'os.makedirs("team_pkg/wu_family", exist_ok=True)\n'))
        for name, desc in WU_MODULES:
            src = (BASELINES / "wu_family" / f"{name}.py").read_text(encoding="utf-8")
            cells.append(_cell("markdown", f"### `wu_family/{name}.py`\n{desc}"))
            cells.append(_cell("code", f"%%writefile team_pkg/wu_family/{name}.py\n" + src))
        cells.append(_cell("code", LOAD_WU % {"version": version, "module": module, "cls": cls, "flags": flags}))
        cells.append(_cell("code", SERVE.replace("TeamPolicy(building_meta_data", "PolicyImpl(building_meta_data")))
    elif version in HBD_VERSIONS:
        module, cls = HBD_VERSIONS[version]
        cells.append(_cell("code", 'os.makedirs("team_pkg/hbd", exist_ok=True)\n'))
        for name, desc in HBD_MODULES:
            src = (BASELINES / "hbd" / f"{name}.py").read_text(encoding="utf-8")
            cells.append(_cell("markdown", f"### `hbd/{name}.py`\n{desc}"))
            cells.append(_cell("code", f"%%writefile team_pkg/hbd/{name}.py\n" + src))
        cells.append(_cell("code", LOAD_HBD % {"version": version, "module": module, "cls": cls, "flags": flags}))
        cells.append(_cell("code", SERVE.replace("TeamPolicy(building_meta_data", "PolicyImpl(building_meta_data")))
    elif version == "climate_select":
        import base64, io, zipfile
        viet = BASELINES / "viet_rbl"
        cells.append(_cell("code", 'os.makedirs("team_pkg/hbd", exist_ok=True)\n'))
        for name, desc in HBD_MODULES[:3]:
            src = (BASELINES / "hbd" / f"{name}.py").read_text(encoding="utf-8")
            cells.append(_cell("markdown", f"### `hbd/{name}.py`\n{desc}"))
            cells.append(_cell("code", f"%%writefile team_pkg/hbd/{name}.py\n" + src))
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            for rel in VIET_DATA:
                z.write(viet / rel, rel)
        b64 = base64.b64encode(buf.getvalue()).decode()
        cells.append(_cell("markdown", "### Nền Viet (Read Between the Lines, Apache-2.0)\n"
                         "Repo github.com/Viet1004/neurips2026-smart-buildings-read-between-the-lines (commit trong "
                         "SOURCE_COMMIT), dựng trên cpu_b của Daniel Wu (Apache-2.0, xem NOTICE). Ô dưới giải nén trọng "
                         "số cpu_b, cổng tin cậy và tham số đã tune; các file .py của họ ghi nguyên văn ở các ô sau."))
        cells.append(_cell("code", "import base64, io, zipfile\n"
                           "os.makedirs('team_pkg/viet_rbl/policies', exist_ok=True)\n"
                           f"zipfile.ZipFile(io.BytesIO(base64.b64decode('{b64}'))).extractall('team_pkg/viet_rbl')\n"))
        for name in VIET_PY:
            src = (viet / "policies" / f"{name}.py").read_text(encoding="utf-8")
            cells.append(_cell("code", f"%%writefile team_pkg/viet_rbl/policies/{name}.py\n" + src))
        cells.append(_cell("markdown", "### `climate_select.py` (nhóm tự viết)\nChọn nền theo nhiệt độ ngoài trời ở bước đầu (exp33). "
                         "Cờ exp35: `daily_reselect` (D, mỗi nửa đêm chọn lại nền theo nhiệt độ trung bình 48 h) và "
                         "`comfort_guard` (G, Viet làm lệch nhiệt quá 0,5 K trong giờ có người thì chuyển hẳn sang HBD)."))
        cells.append(_cell("code", "%%writefile team_pkg/climate_select.py\n" + module_source("climate_select")))
        cells.append(_cell("code", LOAD_SELECT % {"version": version, "flags": flags}))
        cells.append(_cell("code", SERVE.replace("TeamPolicy(building_meta_data", "PolicyImpl(building_meta_data")))
    elif version == "own_twin":
        cells.append(_cell("code", 'os.makedirs("team_pkg/own_twin", exist_ok=True)\n'
                                   'open("team_pkg/own_twin/__init__.py", "w").close()\n'))
        src = (BASELINES / "own_twin" / "twin.py").read_text(encoding="utf-8")
        cells.append(_cell("markdown", "### `own_twin/twin.py` (nhóm tự viết toàn bộ)\n"
                         "Bản sao số từng vùng (ARX bậc 2 dạng ẩn, học online bằng RLS) + đường dốc khởi động sáng "
                         "từng vùng tự chỉnh + điều phối AHU/van theo chi phí của hàm thưởng + phát hiện ngày nghỉ."))
        cells.append(_cell("code", "%%writefile team_pkg/own_twin/twin.py\n" + src))
        cells.append(_cell("code", LOAD_TWIN % {"version": version, "flags": flags}))
        cells.append(_cell("code", SERVE.replace("TeamPolicy(building_meta_data", "PolicyImpl(building_meta_data")))
    else:
        for name, desc in MODULES:
            cells.append(_cell("markdown", f"### `{name}.py`\n{desc}"))
            cells.append(_cell("code", f"%%writefile team_pkg/{name}.py\n" + module_source(name)))
        cells.append(_cell("code", LOAD % {"version": version, "flags": flags}))
        cells.append(_cell("code", SERVE))
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                                      "name": "python3"},
                                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", required=True)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--flags", default="", help="TEAM_FLAGS (v0–v2) hoặc WU_PARAMS JSON (v3+)")
    ap.add_argument("--title", default="", help="tên thí nghiệm, ví dụ exp02_pi_only")
    a = ap.parse_args()
    name = a.title or f"submission_{a.version}"
    path = build(a.version, a.out or REPO / "notebooks" / "submissions" / f"{name}.ipynb", a.flags, a.title)
    print(path)
