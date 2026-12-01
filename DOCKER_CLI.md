# Demo Batch CLI bằng Docker Compose

## 1. Chọn thư mục trên host

Sao chép `.env.example` thành `.env` rồi chỉnh ba đường dẫn:

```dotenv
MYTV_IMAGE=mytv-recsys:1.0.0
MYTV_RAW_DIR=/home/mytv/raw_data
MYTV_RUNTIME_DIR=/home/mytv/runtime
MYTV_CONFIG_FILE=/home/mytv/config/batch.json
```

`MYTV_RAW_DIR` phải là thư mục batch chứa trực tiếp `duration/`, `tags/`,
`content_tags/`, `mytv_vmp_content/` và `month_mytv_info.parquet`. Tạo sẵn các
thư mục host trong `.env`; Compose kiểm tra chúng và file config tồn tại, không
âm thầm tạo nhầm nguồn mount. `MYTV_RUNTIME_DIR` lưu output của các job.

## 2. Cấu hình pipeline

Tạo `batch.json` tại `MYTV_CONFIG_FILE` từ
`configs/batch.docker.example.json`. Chỉnh các tham số model/pipeline trong
JSON. `.env` chỉ chứa image tag và đường dẫn host.

`device` mặc định là `cuda` và áp dụng chung cho scorer XGBoost cùng FCN. Khi
chạy retrain/inference với cấu hình đó, dùng Compose GPU override ở cuối tài liệu;
host cần NVIDIA GPU và NVIDIA Container Toolkit. Nếu chạy trên CPU, đổi
`"device"` thành `"cpu"` trong `batch.json`. `auto` tự chọn GPU nếu khả dụng,
nếu không thì dùng CPU.

Để giới hạn lịch sử tương tác dùng cho inference, sửa `inference_history_days`
trong `batch.json` (ví dụ `30`). Giá trị dương chỉ giữ tương tác trong khoảng
`start_at < create_date <= end_at`; `null` giữ toàn bộ lịch sử. `end_at` lấy từ
`--data-end-at` nếu được truyền, nếu không là timestamp tương tác mới nhất đã
Prepare. Thay đổi JSON không cần build lại image. Sau đó chạy inference như thường:

```bash
docker compose run --rm cli run-inference
```

Với cấu hình mẫu, batch id mặc định là `data`; `incoming_root` là `data`, nên
chương trình đọc raw files tại `/app/data/data/` trong container. Compose mount
`MYTV_RAW_DIR` đúng vào thư mục đó. Không đổi `default_batch_id` nếu vẫn giữ
mount trực tiếp này. Muốn chọn batch khác, cần đổi cả mount target/cấu hình cho
khớp.

Các thư mục runtime trong container là:

```text
/app/data/gxep_batch/work          Prepared Dataset, logs, models
/app/data/gxep_batch/delivery      ba file output và CURRENT.json
/app/data/gxep_batch/model_registry model được promote
```

Chúng lần lượt nằm dưới `work`, `delivery` và `model_registry` trong
`MYTV_RUNTIME_DIR` trên host. Raw files và model artifacts không nằm trong image.

## 3. Build hoặc pull image

Build từ source:

```bash
docker compose build cli
```

Hoặc đặt image tag đã phát hành trong `.env`, rồi pull:

```bash
# MYTV_IMAGE=your-dockerhub-user/mytv-recsys:1.0.0 trong file .env
docker compose pull cli
```

## 4. Chạy các job

`make-ready` tạo READY nếu chưa có. Nếu `_READY.json` tồn tại và hợp lệ, lệnh
xác nhận rồi giữ nguyên. Nếu manifest hiện tại lỗi, sửa input và xóa manifest lỗi
trước khi tạo lại. Sau đó chạy prepare một lần cho input/cửa sổ dữ liệu đó, rồi
retrain và inference khi cần:

```bash
docker compose run --rm cli make-ready
docker compose run --rm cli prepare-data
docker compose run --rm cli run-retrain
docker compose run --rm cli run-inference
```

Wrapper đọc `batch.json`, tự truyền config và batch id mặc định vào Batch CLI.
Có thể ghi đè khi cần:

```bash
docker compose run --rm cli run-retrain --data-end-at "2025-02-15T23:59:59+07:00"
docker compose run --rm cli run-inference --model-path /app/data/gxep_batch/model_registry/...
```

`--config` và `--batch-id` tường minh cũng được chuyển tiếp. Chỉ thay đổi code
hoặc dependency mới cần build image lại; chỉnh batch config hay các đường dẫn host
thì không cần build lại.
