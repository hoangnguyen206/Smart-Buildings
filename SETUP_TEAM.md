# Hướng dẫn cho nhóm (Smart Buildings – môn Học máy)

Repo này là bản sao của [starter kit chính thức](https://github.com/smart-buildings-2026/starter-kit) (giữ nguyên lịch sử commit và license Apache-2.0), cộng thêm vài file cho nhóm:

| File / thư mục | Dùng để |
| --- | --- |
| `setup_windows.bat` | Cài môi trường conda `smart-buildings` (Python 3.12) và chạy thử |
| `SETUP_TEAM.md` | File này |
| `experiments/EXPERIMENTS.md` | Nhật ký thí nghiệm chung (nguồn cho report) |
| `notebooks/` | Notebook EDA và notebook nộp Kaggle |

## 1. Lấy code về (2 bạn còn lại)

```bash
git clone https://github.com/hoangnguyen206/Smart-Buildings.git
cd Smart-Buildings
```

Chủ repo cần vào **Settings → Collaborators** trên GitHub để mời 2 bạn, thì 2 bạn mới push được.

## 2. Cài môi trường

Yêu cầu **Python 3.12** (không dùng được 3.10/3.11). Phiên bản thư viện được ghim khớp với môi trường Kaggle: `numpy 2.0.2`, `numba 0.60.0` — đừng tự nâng cấp.

**Windows + Anaconda (khuyên dùng):** mở *Anaconda Prompt*, `cd` vào thư mục repo, chạy:

```bat
setup_windows.bat
```

Lần đầu mất vài phút. Những lần sau chỉ cần `conda activate smart-buildings`.

**Cài tay (Windows/macOS/Linux):**

```bash
conda env create -f environment.yml      # hoặc: python3.12 -m venv .venv
conda activate smart-buildings           # hoặc: .venv\Scripts\activate (Windows) / source .venv/bin/activate
pip install -e .
python -c "import numpy, numba; print(numpy.__version__, numba.__version__)"   # 2.0.2 0.60.0
```

Ai làm phần RL/mạng nơ-ron thì cài thêm PyTorch bản CPU: `pip install torch --index-url https://download.pytorch.org/whl/cpu`

**VS Code:** `Ctrl+Shift+P` → *Python: Select Interpreter* → chọn `smart-buildings`.

## 3. Chạy thử

```bash
# Xem 1 kịch bản (action/observation) và chạy nhanh
python -m smart_buildings.run_environment --building building_train_1 --weather fairbanks_1

# Smoke test: 1 ngày mô phỏng (288 bước), chỉ để kiểm tra code chạy
python -m smart_buildings.evaluate --policies pid_water --buildings building_train_1 --weathers atlanta_2 --steps 288

# Đánh giá đầy đủ 30 kịch bản (mặc định 8640 bước = 30 ngày)
python -m smart_buildings.evaluate --policies pid_water
```

Thời gian (đo trên máy ảo, 1 nhân CPU): khoảng 15–20 giây cho mỗi ngày mô phỏng, tức khoảng 8–10 phút cho 1 kịch bản đầy đủ và 4–5 giờ cho cả 30 kịch bản nếu chạy tuần tự. Máy thật có thể nhanh hơn; chạy song song nhiều kịch bản sẽ giảm đáng kể. Khi dev chỉ chạy vài kịch bản; khi chốt kết quả mới chạy đủ 30. Kết quả nằm trong `smart_buildings/results/` (không đưa lên git).

## 4. Viết policy

**Policy của nhóm là `team`**. Mỗi người chỉ sửa file module của mình trong `smart_buildings/baselines/`:

| File | Ai | Phần action |
| --- | --- | --- |
| `team_supervisor.py` | Hưng | lịch vận hành: dải nhiệt độ mục tiêu, chế độ, ép bật/tắt máy |
| `team_plant.py` | Duy | AHU (gió cấp, áp tĩnh, hồi lưu, bật/tắt) + nước nóng |
| `team_zone.py` | Hoàng | damper + van reheat từng zone |
| `team_policy.py`, `team_common.py` | Hoàng (khung) | ghép 3 module, cờ bật/tắt, chặn module ghi sai phần action. Không sửa |

```bash
python -m smart_buildings.evaluate --policies team --buildings building_train_1 --weathers atlanta_2 --steps 288   # chạy thử
python -m smart_buildings.baselines.team_policy        # so action với pid_water: thấy module của mình bắt đầu khác từ bước nào
TEAM_FLAGS="zone_pi=1" python -m smart_buildings.evaluate --policies team ...           # bật/tắt kỹ thuật (ablation)
```

Trên Command Prompt (Windows) đặt cờ bằng `set TEAM_FLAGS=zone_pi=1` rồi chạy lệnh như thường; bỏ cờ bằng `set TEAM_FLAGS=`.

Mỗi kỹ thuật = một cờ trong `FLAGS` của module (mặc định `False` cho đến khi chứng minh có lợi). Đo điểm thật trên Kaggle bằng `notebooks/eval_harness.ipynb` (10 kịch bản dev trong `experiments/dev_scenarios.txt`).

Ghi chú chung cho mọi policy:

- Sửa `smart_buildings/baselines/transfer_policy.py` (docstring đầu file giải thích interface), hoặc tạo file mới trong `smart_buildings/baselines/` và đăng ký vào `POLICY_MAP` trong `smart_buildings/evaluate.py`.
- Luôn đọc chỉ số action từ `building_meta_data` (`temp_indices`, `pressure_indices`, `recirculation_indices`, `water_indices`, `zone_action_indices`), không hard-code vị trí. Giá trị 0 là giữa dải, **không phải "tắt"**.
- Baseline để đọc/tái sử dụng: `bang_bang.py`, `fixed_setpoint.py`, `pid.py`, `pid_plus.py` (= `pid_water`, baseline mạnh nhất).
- Nộp Kaggle: copy notebook *TransferPolicy Notebook* trên tab Code của cuộc thi, dán class policy vào.

## 5. Quy trình Git

```bash
git checkout -b a/eval-pipeline        # nhánh riêng: a/..., b/..., c/...
# ... sửa code ...
git add <file> && git commit -m "Mô tả ngắn"
git push -u origin a/eval-pipeline     # rồi mở Pull Request vào main trên GitHub
```

- Không push thẳng lên `main`; mỗi PR nhờ 1 bạn xem qua.
- Mỗi thí nghiệm có điểm → thêm 1 dòng vào `experiments/EXPERIMENTS.md`.
- Code lấy từ notebook công khai: để trong file riêng, ghi link nguồn + license ở đầu file.

**Cập nhật khi ban tổ chức sửa starter kit** (simulator đang được vá cho vòng 2):

```bash
git remote add upstream https://github.com/smart-buildings-2026/starter-kit.git   # chỉ làm 1 lần
git fetch upstream
git merge upstream/main
```

## 6. Lỗi hay gặp

- `numba` báo lỗi khi import → numpy bị nâng cấp. Chạy lại `pip install -e .` trong môi trường `smart-buildings`.
- Git báo *dubious ownership* → `git config --global --add safe.directory "<đường dẫn thư mục repo>"`.
- `python` không phải 3.12 → chưa `conda activate smart-buildings`.
