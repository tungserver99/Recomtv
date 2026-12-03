# CODEX IMPLEMENTATION BRIEF — Recomtv: Flexible Prepare, Rolling Train/Test & Complete Profile Inference

**Repository:** https://github.com/tungserver99/Recomtv
**Baseline verified:** `main` at commit `d6f2eccb73cf070bcaed36738c57dc1f464f6c2a` (2026-12-02), `perf: speed up VNPT batch preparation`.
**Owner's goal:** mở rộng code đang chạy tốt bằng các tuỳ chọn, ưu tiên **có thể chạy thử bằng CLI ngay**; không thiết kế lại GxEp, không động tới scheduler trong đợt này.

> **Yêu cầu Codex:** Đọc source mới nhất trên branch làm việc trước khi sửa; commit trên được dùng làm mốc phân tích, không được giả định source vẫn y nguyên nếu repo đã thay đổi. Hãy **thực sự code + test**, không chỉ viết phương án. Không xoá/bẻ gãy luồng legacy; bổ sung opt-in flags và các module/hàm nhỏ, sửa chỗ call tối thiểu. Không cần hỏi lại những quyết định đã được chốt bên dưới. Khi hoàn thành, báo cáo danh sách file thay đổi, cách chạy thử, kết quả test và giới hạn còn tồn tại.

## 0. Phạm vi, thứ tự ưu tiên và nguyên tắc

### Must-have trong đợt này

**P0 — Inference chạy đúng trước:**
1. Cho chọn `profile_selection = "active_mapped" | "mapped_all"`; chế độ mới `mapped_all` lấy **mọi `profile_id` hợp lệ trong canonical profile mapping**, không đòi hỏi profile có tương tác trong inference history. Giữ output định danh bằng profile (`pid`) như hiện tại.
2. Kiểm thử thực tế việc **GxEp** tạo đủ recommendation cho profile có mapping nhưng không có tương tác gần đây; dùng retrieval/popularity fallback có sẵn. Xử lý trường hợp FCN gặp profile chưa có embedding mà không phải train model cold-start khác.
3. Giữ nguyên ba định dạng output VNPT, page validation, shard/merge và Quality Gate. Thêm thống kê cohort cold/warm và kiểm tra độ mới của nội dung ở output.

**P1 — Flexible Prepare và Rolling Train/Test:**
4. Thêm **hai chế độ chuẩn bị watch history:** `full` (cũ, mặc định để tương thích) và `recent`/`reverse` (chỉ chọn partition ngày cần thiết, mới đến cũ; không đọc/giải nén dữ liệu cũ không cần dùng). Giữ lại fast reader, process pool, per-file Parquet cache.
5. Để vẫn inference hết profile khi chọn `recent`, giữ một **profile registry/mapping bền vững**, được bootstrap từ full prepare hoặc nguồn mapping chính thức; cập nhật an toàn theo batch mới. Không tự tạo profile_id cho username chưa có ánh xạ.
6. Cài cấu hình khởi đầu cho **10 ngày Train + 1 ngày Test**, không có Validation dùng độc lập cho model selection; duy trì 4 cửa sổ đang phục vụ training để giảm phạm vi sửa. Sửa **label fit cutoff động**, tránh hardcode 20 ngày và tránh data leakage.
7. Ghi nhận phạm vi thực tế được prepare và phạm vi lịch sử dùng cho inference/training; tránh nhầm lẫn giữa cửa sổ nhãn 11 ngày và lịch sử làm feature.

**P2 — Chính sách candidate nhẹ, cấu hình được:**
8. Giữ ưu tiên content mới có sẵn ở retrieval; **trước hết đo** lượng content mới thực sự đi tới output (1/7/30 ngày), không tăng cứng điểm xếp hạng hoặc đảm bảo quota không được yêu cầu.
9. Cho bật *tuỳ chọn* chính sách consumed theo Movie / Clip / Music: Movie, Clip loại nội dung đã xem; Music chỉ tạm ẩn nội dung đã nghe trong 24 giờ. Bảo đảm không biến mất chức năng `exclude_consumed` legacy khi tắt chế độ mới.

### Không thực hiện

- **Không lập lịch** retrain 6 giờ/lần hoặc inference 3 giờ/lần, không sửa cron, `production/scheduler.py`, UI `Run now`, worker daemon. Chỉ để CLI hiện tại chạy thành công để owner test trước. Sau này mới đấu nối lịch: mỗi lần retrain/inference phải dùng đúng prepared snapshot; retrain và inference có thể độc lập.
- Không thay thuật toán / loss / feature list của GxEp, không thêm model mới, không hyperparameter tuning hoặc nhiều lần retrain, không bỏ Quality Gate, không thêm online service/API.
- Không đổi contract đầu ra hoặc chuyển từ `profile_id` sang `username`.
- Không thay việc đọc **mọi bảng** thành incremental một cách tùy tiện: tập trung tối ưu `watch_history_v2`. Catalog, rule, tag, customer metadata phải tiếp tục được cập nhật từ snapshot phù hợp.
- Không tuỳ tiện xóa code cũ hoặc thay logic `full` thành logic mới; luôn có công tắc rollback.

## 1. Những gì đã kiểm tra trong source (phân biệt hiện trạng với yêu cầu mới)

| Thành phần | Thực tế ở commit baseline | Việc cần làm |
|---|---|---|
| `recsys_vnpt/vnpt_reader.py::_data_files()` | `folder.rglob("*")`, tìm mọi file `.deflate` / `.parquet` | Thêm **helper chọn file watch theo partition** mới, không thay global reader cho các bảng khác |
| `recsys_vnpt/prepare.py::_iter_duration_chunks()` | Gọi `_data_files(..., "watch_history_v2")` rồi xử lý cache/ProcessPool | Cho phép truyền danh sách file được chọn hoặc `read_plan` |
| `prepare.py::_stream_duration_dataset()` | Canonical hoá các chunk, xây mapping từ các cặp `(profile_id, username/member_id)` trong lịch sử được đọc | Truyền `read_plan`, xây/merge registry tách khỏi lịch sử ngắn |
| `prepare.py::prepare_canonical_project()` | Lưu `interactions`, `interactions_by_date`, `profile_mapping`, `playback_events`, label contract; fit label contract với **20 ngày cứng** | Ghi manifest phạm vi đọc, mapping registry, cutoff fit động |
| `recsys_vnpt/temporal.py::derive_relative_temporal_windows()` | 5 cửa sổ: `train_1, train_2, train_3, validation, test`; thời lượng `3*time_train + time_valid + time_test` (giờ) | Dùng `72,24,24` để được 10 ngày Train + 1 ngày Test; có thể giữ tên `validation` vì API cũ |
| `recsys_vnpt/content_scorer.py::_training_windows()`; `rule_scorer.py::train_rule_scorer()` | Trên test/serving sử dụng 4 cửa sổ đầu cho training | Không xoá `validation.parquet` chỉ vì tên gọi |
| `recsys_vnpt/orderings.py::fit_fcn()` | Ghép `train_1..3` + `validation` vào train, fixed epoch; vẫn truyền bộ validation cho `train_model` nhưng selector cố ý chọn checkpoint cuối | Giữ tính tương thích; nếu chỉnh thì phải chứng minh không thay kết quả train mặc định |
| `recsys_vnpt/batch_runner.py::_profile_ids()` | `sorted(active_profiles & mapped_profiles)` | Bổ sung `mapped_all` (opt-in; có metrics) |
| `recsys_vnpt/serving.py::recommend_profiles()` | Yêu cầu profile có trong mapping; xử lý theo `profile_id` | Giữ invariant; test GxEp cho profile không có history |
| `recsys_vnpt/retrieval.py` | `exclude_consumed=True`; popularity fallback; recency source và reserved candidates | Tái sử dụng, chỉ thêm tuỳ chọn policy và output audit |
| `recsys_vnpt/batch_contracts.py::BatchConfig` | Đã có `time_train`, `time_valid`, `time_test`, `inference_history_days`, `max_profiles`, recency knobs | Thêm ít trường config rõ nghĩa, validate và hash đúng |
| `recsys_vnpt/prepared_dataset.py` | Cache keyed bởi fingerprint của input **và** preparation config, cần đủ canonical/temporal artifacts | Bổ sung read mode, horizon, mapping snapshot/version vào cache identity; không tái dùng nhầm |
| `recsys_vnpt/batch_cli.py` | Có `prepare-data`, `run-retrain`, `run-inference`, `--data-end-at` cho hai lệnh cuối | Giữ CLI; bổ sung config, tùy chọn cần thiết cho prepare nếu phải chọn cutoff rõ ràng |

**Quan trọng:** `time_valid` hiện đang được sử dụng như **cửa sổ training thứ tư** trong production. Chỉ đổi tên nó thành `validation` trong báo cáo đã gây hiểu nhầm; không nên xóa window/artefact một cách máy móc. Chỉ cần giữ 4 window pre-test, không dùng chúng làm validation độc lập khi chọn model.

## 2. Thiết kế config: mới opt-in, default cũ không đổi

Đề xuất thêm các trường phẳng vào `BatchConfig` để phù hợp kiểu config JSON hiện có (Codex có thể chỉnh tên ít nếu nhất quán và cập nhật đầy đủ docs/tests):

```json
{
  "profile_selection": "active_mapped",
  "prepare_watch_mode": "full",
  "prepare_watch_lookback_days": null,
  "prepare_partition_late_days": 1,
  "profile_registry_mode": "existing_or_bootstrap",
  "label_fit_policy": "legacy_20d",
  "consumed_policy": "legacy",
  "music_recommend_cooldown_hours": 24,
  "content_freshness_audit": true
}
```

- `profile_selection`: `active_mapped` để rollback, `mapped_all` để test mới.
- `prepare_watch_mode`: `full` = **giữ nguyên hiện trạng**; `recent` = chỉ các file có partition liên quan; `recent` yêu cầu `prepare_watch_lookback_days` số nguyên dương (hoặc xây từ windows và warm-up, xem mục 4); không mặc định cắt 11 ngày.
- `prepare_partition_late_days`: số ngày đệm để không bỏ sót file ở ranh giới; phải giải thích đây chỉ là heuristic an toàn, không chứng minh được partition chứa mọi event đúng ngày nếu nguồn sai hoàn toàn. File không thể suy ra partition phải xử lý theo chính sách an toàn, **không được âm thầm bỏ qua**.
- `profile_registry_mode`: dùng registry hiện có; lần đầu tạo từ `full`, hoặc từ bảng ánh xạ hợp lệ độc lập nếu có. Khi đang chạy `recent` và registry chưa tồn tại thì **báo lỗi hướng dẫn chạy full bootstrap**, không tự đọc full ngầm hoặc sinh ID. Không tự suy ra profile từ bảng `it_customer_info` chỉ có `username`.
- `label_fit_policy`: `legacy_20d` là chế độ không đổi cho config cũ; `pre_test` là chế độ mới fit chỉ trên dữ liệu trước khi Test bắt đầu. Flex config phải bật `pre_test`.
- `consumed_policy`: `legacy` (exclude toàn bộ consumed trong *history được nạp* như hiện tại), `by_family` (Movie/Clip/Music như mục 6). Có thể triển khai P2 sau P0/P1, không chặn việc test inference.
- `content_freshness_audit`: xuất thống kê cho output, không đổi ranking.
- `max_profiles=0`: vẫn có nghĩa **không giới hạn**; giữ việc sampling theo hash cho test.
- `inference_history_days`: **khác với** `time_test` và khác với `prepare_watch_lookback_days`; nếu `null` trong `recent` mode, phải thông báo rõ chỉ dùng lịch sử đã được prepare, không thể gọi đó là full history.

**Cấu hình dành cho thử nghiệm** sau khi Codex triển khai (file mới `configs/batch.gxep.flex.test.json`; đổi thư mục theo máy thực tế):

```json
{
  "schema_version": 1,
  "domain": "all",
  "incoming_root": "data",
  "work_root": "data/gxep_flex_test/work",
  "delivery_root": "data/gxep_flex_test/delivery",
  "model_registry": "data/gxep_flex_test/model_registry",
  "combination": "GxEp",
  "input_wait_seconds": 0,
  "min_free_bytes": 0,
  "num_shards": 16,
  "workers": 1,
  "prepare_workers": 4,
  "max_profiles": 1000,
  "gate_evaluation_profiles": 500,
  "fcn_epochs": 2,
  "fcn_schedule_epochs": 30,
  "time_train": 72,
  "time_valid": 24,
  "time_test": 24,
  "profile_selection": "mapped_all",
  "prepare_watch_mode": "recent",
  "prepare_watch_lookback_days": 30,
  "prepare_partition_late_days": 1,
  "profile_registry_mode": "existing_or_bootstrap",
  "label_fit_policy": "pre_test",
  "inference_history_days": 30,
  "recency_candidates_per_rule": 8,
  "recency_reserved_per_rule": 8,
  "recency_max_age_days": 30,
  "consumed_policy": "legacy",
  "content_freshness_audit": true
}
```

**Lưu ý quan trọng:** `30` ngày ở đây là **tham số thử nghiệm**, không phải yêu cầu thuật toán; 10 Train + 1 Test là 11 ngày, phần còn lại làm lịch sử khởi động và feature. Các feature có tên 90d sẽ dựa trên tối đa 30 ngày khả dụng trong cấu hình này. Không được quảng cáo kết quả tương đương chế độ `full` nếu lịch sử đã bị cắt.

Nên tạo thêm `configs/batch.gxep.flex.full-test.json` giống cấu hình trên nhưng `prepare_watch_mode=full`, không đặt `prepare_watch_lookback_days`. **Giữ cùng `work_root`** (để registry bootstrap dùng chung) vì `prepared_dataset_paths()` đã tách artifact theo cấu hình; có thể dùng `delivery_root` và `model_registry` riêng để tránh lẫn bản giao/model. Nếu Codex quyết định đưa registry vào path chung độc lập, phải ghi rõ cả hai config trỏ tới cùng registry snapshot.

## 3. P0 — Inference tất cả profile_id đã biết

### 3.1. Chọn cohort

Điểm sửa: `recsys_vnpt/batch_runner.py::_profile_ids()` và nơi gọi trong `run_inference_batch()`.

Pseudocode yêu cầu:

```python
mapped = read_canonical_profile_ids(canonical / "profile_mapping.parquet")
if config.profile_selection == "active_mapped":
    selected = mapped & active_in_inference_window
else:  # mapped_all
    selected = mapped
selected = stable_sample(sorted(selected), config.max_profiles)
```

- **Không đọc toàn bộ interactions chỉ để tìm active profiles** khi `mapped_all`: đọc mapping (cột `profile_id`) trước; thống kê active bằng cách đọc ngày/phần tương tác **khi cần**, tránh vô hiệu hóa cải tiến tốc độ.
- `mapped_all` phải bao gồm profile cũ, không xem trong 30 ngày gần đây, nếu có mapping hợp lệ từ registry (mục 4).
- Các profile không có `profile_id` trong bất cứ dữ liệu nào vẫn chưa thể serve theo `pid`: không tạo ID giả, chỉ ghi metrics hạn chế nguồn.
- Không thay `assign_shards`, `recommend_profiles` nhận input profile IDs, `serialize_assembled_output` hay `build_profile_grouping`.
- Nhận diện các profile có lịch sử và không có trong cửa sổ đang dùng rồi log: `mapped_profiles_total`, `active_profiles_in_window`, `selected_profile_count`, `selected_with_history`, `selected_without_history`, `missing_mapping_count` (nếu có căn cứ), `coldstart_fallback_profiles`, `pages_exported`.

### 3.2. Cold-start đi trọn pipeline GxEp

**Đừng giả định** retrieval có popularity fallback thì đầu ra chắc chắn hợp lệ. Kiểm tra end-to-end trên `combination=GxEp`:

- Retrieval không có `rule affinity`, tag, co-watch từ profile: vẫn lấy rule/content phổ biến hợp lệ + catalog recency và giữ quota.
- GBDT nhận features lịch sử bằng 0/default hợp lệ.
- FCN `fcn_official`: profile có mapping nhưng **không xuất hiện ở vocabulary training** phải được encode bằng unknown/OOV hoặc fallback đã có. Nếu nhánh `GxEp` lỗi / NaN / empty cho nhóm này, thêm fallback **ở scoring cho riêng cold profile**, dùng GBDT + heuristic hiện có (hoặc existing segment heuristic nếu sẵn) và ghi counters. **Không** train model mới, không chuyển warm profiles khỏi GxEp.
- Đảm bảo `recommend_profiles()` trả trang cho đúng mọi profile được chọn; không âm thầm drop. Giữ các ràng buộc 20 normal rule và page/content quota như output validator yêu cầu.
- Hiện `serving.py::load_serving_context()` lấy cutoff từ `max(interactions.create_date)`; sửa để ưu tiên **cutoff T đã được yêu cầu/manifest cho serving**, đặc biệt khi không có tương tác mới nhưng có content mới. Tuyệt đối chỉ dùng metadata tồn tại tại hoặc trước T (as-of), không nhìn vượt cutoff.
- Nếu toàn bộ inference history window không có event nhưng canonical mapping + catalog hợp lệ, không fail chỉ vì `_profile_ids()` không tìm được `active_profiles`. Xem lại `load_serving_context`/popularity/scorer-scope cho empty history; có đường fallback deterministic an toàn hoặc **fail rõ** khi thật sự không đủ catalog, không xuất trang sai.

### 3.3. Output không được đổi format

Đảm bảo ba file và thứ tự id khớp nhau:

- `f_personalized_homepage_rule_...json`: `pid` = `profile_id`.
- `f_personalized_rule_content_...csv`: mỗi dòng đầu bằng `profile_id|`.
- `f_profile_grouping_...json`: `pid`, `mid`, `gid` theo contract hiện hành; `mid` lấy mapping đã biết, không bịa.

Không xuất theo `username`, không đổi format metadata, không đổi điều kiện `merge_shards()` / validation. Cần test 2 profile cùng username vẫn ra **hai bản ghi** và cold profile xuất **chính xác một lần**.

## 4. P1 — Prepare Data với hai cơ chế `full` và `recent`

### 4.1. Chọn partition trước khi đọc dữ liệu

Đề xuất module/helper mới, ví dụ `recsys_vnpt/watch_partition_selector.py` với API tương đương:

```python
select_watch_files(source_root, *, mode, cutoff, lookback_days,
                   late_days) -> WatchReadPlan
```

`WatchReadPlan`: `selected_files`, `discovered_files`, `skipped_files`, `selected_partitions`, `min_partition_date`, `max_partition_date`, `start_at`, `end_at`, `unknown_partition_files` (có thể dataclass).

- Ở `full`: trả về toàn bộ file như `_data_files()` hiện tại, vẫn giữ thứ tự ổn định.
- Ở `recent`: lấy `data_date=YYYYMMDD` (có thể cả `data_month=YYYYMM` / các convention hỗ trợ thực sự trong input) từ **đường dẫn**; chọn ngày/ngày tháng giao `[T - lookback_days - late_days, T]` theo ngày partition; đi từ partition **mới nhất về cũ nhất**; khi chạm giới hạn thì dừng chọn, không giải nén/nghịch file ngoài khoảng.
- File `.deflate`/`.parquet` không rõ ngày partition: không được bỏ đi không log. Có thể `include` an toàn hoặc `fail` với lỗi giải thích; policy rõ ràng, không làm silent data loss. Nếu một partition tháng giao ngày thì chọn cả tháng và lọc bản ghi sau.
- **Chọn file bằng partition chỉ là tối ưu I/O**: tiếp tục filter từng row theo `create_date`/event-time thực tế sau reader để không lẫn sự kiện sau T hoặc ngoài start. Không dùng `filename_date` thay event time cho nhãn; log số bản ghi sai lệch partition-vs-event-time.
- Giữ nguyên parser deflate, projections `PREPARE_WATCH_COLUMNS`, ProcessPoolExecutor, per-file cache, chunked canonical và `interactions_by_date`. Không đọc file rồi mới filter nếu có thể chọn trước.
- Không sửa `_data_files()` cho các bảng `content`, `customer`, `tag`, `rule`. **Không làm mất catalog mới** chỉ vì watch lookback ngắn.

### 4.2. Xác định thời điểm và horizon chính xác

- Xác định `T` từ **cutoff của snapshot/batch** hoặc thời điểm chuẩn hoá được user truyền (nếu có) và log thành `effective_data_end_at`. Không phụ thuộc vào clock hệ điều hành hay một cách ngầm định vào `max_event` khi nguồn có dữ liệu mới nhưng chưa ai xem.
- Với lệnh `prepare-data` hiện tại chưa có `--data-end-at`, cân nhắc thêm option **nếu cần** để test manual cutoff; hoặc lấy `data_cutoff`/snapshot metadata do `_READY.json` hỗ trợ và truyền xuyên các tầng. Không tạo hai cách tính T mâu thuẫn giữa prepare / retrain / inference.
- Với cửa sổ 10d train + 1d test, **tối thiểu** phải có `3*time_train + time_valid + time_test = 264 giờ` dữ liệu nhãn. `prepare_watch_lookback_days=30` thì có thêm khoảng 19 ngày lịch sử trước window (trừ chênh về ranh giới); **cần lịch sử trước train để features**, dù không cần đầy đủ 30/90 ngày.
- Nếu người dùng yêu cầu `--data-end-at` cũ hơn phạm vi của prepared recent snapshot, phải **fail-fast** với lỗi thể hiện coverage/earliest available, không ngầm huấn luyện trên dữ liệu khác hoặc silently thiếu nhãn. Có thể tạo một prepared artifact riêng cho T đó.
- `inference_history_days` không được vượt coverage đã prepare nếu code không thể đọc bổ sung; nếu `null` thì dùng toàn bộ lịch sử có trong prepared artifact nhưng log `effective_history_start`, `history_truncated_by_prepare=true` trong `recent` mode.
- Nếu nguồn partition không đủ 11 ngày dữ liệu label, báo thiếu hoặc không có positive rõ ràng, không tự động thêm dữ liệu ngoài cutoff.

### 4.3. Mapping tồn tại lâu hơn thời gian đọc history

**Bắt buộc**: Profile A đã xuất hiện ở lịch sử 6 tháng trước nhưng không có interaction mới vẫn phải phục vụ khi `mapped_all`. Chỉ chạy lại `prepare.py::_mapping_from_pair_counts()` trên recent history là **không đủ**.

Đề xuất tách dữ liệu nhỏ theo trách nhiệm:

- `profile_registry` (bền vững dưới `work_root`/snapshot mapping artefact): `(profile_id, username, member_id, mapping provenance/last_seen/validity nếu có)`. Bootstrap từ **full prepare** hoặc mapping nguồn VNPT độc lập nếu được cung cấp; subsequent recent prepare merge cặp định danh hợp lệ **mà không làm mất profile cũ**.
- Khi cùng `profile_id` xuất hiện với username/member khác: kiểm tra conflict, có chính sách ưu tiên rõ ràng theo chứng cứ và thời gian/nguồn; **không tự đảo mapping tuỳ tiện** hoặc lấy nhầm `mid` khách hàng. Lưu conflict report và fail/quarantine trường hợp mơ hồ.
- Mapping registry phải gắn version/fingerprint/snapshot identity; prepared artefact dùng mapping snapshot cố định trong run, không thay giữa các shard hoặc run.
- `profile_mapping.parquet` ở canonical hiện tại vẫn là input chuẩn cho serving. Nếu cần, xuất mapping từ registry sau merge, tương thích schema cũ và extra fields được xử lý an toàn.
- Registry **không thay thế interaction history**: chỉ biết profile tồn tại, không thể khôi phục các lần xem cũ từ một bảng ID. Nếu không có registry lúc chạy `recent`, yêu cầu bootstrap `full` một lần hoặc bảng nguồn chính thức; không âm thầm chỉ phục vụ những profile vừa xem.
- Tài khoản tồn tại trong `it_customer_info` nhưng không có `profile_id` trong mọi nguồn: giữ như giới hạn dữ liệu VNPT, không chuyển output sang username hay tự sinh ID.

### 4.4. Cache + độ đúng / hiệu năng

- `prepared_dataset.py::preparation_config()` cần thêm mode/horizon/partition padding/registry identity và `label_fit_policy`; cập nhật contract version nếu cần và giữ đọc legacy artifact khả thi.
- Không tái dùng `prepared_dataset` cũ khi các tham số làm đổi history hoặc mapping. Cache của **từng raw file** vẫn tái sử dụng khi file unchanged.
- Không làm cơ chế chuẩn hoá/label/sessions đọc lại toàn bộ raw watch history do một helper khác gọi ngầm. Kiểm tra mọi code path `prepare_canonical_project` → `_stream_duration_dataset` → playback/label/readers.
- Log `files_discovered`, `files_selected`, `files_skipped`, `partitions_selected`, `min/max source partition`, `event_time_min/max`, `source_rows_read`, `rows_kept`, `cache_hits`, `read_seconds`, `canonical_seconds`, `effective_data_end_at`, `mapping_profiles_total`.
- Nếu `full` và `recent` cùng đủ dữ liệu cho một vùng cutoff và registry là như nhau, output của bộ label/interactions **trên vùng giao** phải khớp (cho phép sai khác feature do lịch sử bị cắt, và điều đó phải được report, không được cố gọi là giống hệt).

## 5. P1 — Rolling 10 ngày Train + 1 ngày Test + label chuẩn hoá động

### 5.1. Không phải viết lại training loop

Cấu hình đã tương thích với window structure hiện tại:

```json
{
  "time_train": 72,
  "time_valid": 24,
  "time_test": 24
}
```

Tất cả tính bằng **giờ**. `train_1..3` mỗi cửa sổ 72 giờ = 9 ngày; window có tên `validation` 24 giờ là **ngày train thứ 10**; `test` 24 giờ là ngày thứ 11, chỉ dùng đánh giá/gate:

```
[T-11d                         T-2d] [T-2d  T-1d] [T-1d  T]
        Train 1,2,3 (9d)         train_4(*)       Test (1d)
(*) trong schema legacy tên là validation, nhưng được gộp vào training
```

**Đừng** làm thay đổi tên file `temporal/validation.parquet` hoặc mặc định ép `time_valid=0` vì `temporal.py`, `prepared_dataset.py`, `fit_fcn`, scorer và test đang phụ thuộc window đó. Không dùng validation là tập đánh giá chọn checkpoint/bundle trong luồng production mới; Quality Gate chỉ chấm Test. Dùng `run-retrain` **một lần**, không có final retrain.

### 5.2. Fit label contract theo train cutoff động

Hiện có hai vị trí hardcode `-pd.Timedelta(days=20)`:

- `recsys_vnpt/prepare.py` (canonical `label_fit_cutoff`),
- `recsys_vnpt/pipeline_v2.py` nhánh `data_end_at` manual.

Sửa thành helper chung xác định **test label start boundary** của các temporal windows và fit label contract **chỉ bằng playback events trước thời điểm bắt đầu Test**, vì window `validation` nay là training. Đừng tính từ `time_valid + time_test` như protocol cũ. Nếu dùng elapsed-hour thay vì temporal windows, trước Test là `T - time_test` (24h ở ví dụ), nhưng phải thống nhất inclusive/exclusive với `derive_relative_temporal_windows()` (đang dùng nanosecond boundary) và `event_end` của playback labels.

**Tại sao:** Label Contract ước lượng watch-time cap và tham số chuẩn hoá nhãn từ training data. Không fit trên 1 ngày Test, không hardcode 20 ngày, không làm tròn sai về 23:59:59 khi `T` không phải cuối ngày. Helper cần dùng cho cả **canonical chuẩn bị** và **manual temporal build** (tránh lệch ngày). Việc gọi `fit_label_contract` phải xử lý dataset ít dữ liệu, báo lỗi rõ thay vì fallback về ngày 2025 cố định.

Kiểm tra `label_contract_hash`, `fit_cutoff`, actual max-event-used-to-fit và version được ghi vào artifact/bundle. Với mode `full` nhưng config training window cũ, **đừng vô tình đổi ngữ nghĩa không được opt-in**: nếu cần `label_fit_policy="legacy_20d"|"pre_test"`, chọn legacy mặc định, `pre_test` trong flex config; nhưng hạn chế thêm flag nếu có thể derive trực tiếp từ mode/protocol mà không đánh đổi backward compatibility.

### 5.3. Leakage và so sánh model

- `Test` hoàn toàn nằm sau Train và không lọt vào train feature/label fit/negative sampling.
- Tất cả metadata thuộc quá khứ của mỗi mẫu phải được lấy `as_of` tại `window.history_end` (giữ cơ chế existing `membership_and_rules_as_of`, content version as-of).
- Khi chọn T manual, không để metadata hoặc tương tác sau T xuất hiện trong validation/test/train/retrieval.
- GxEp giữ nguyên GBDT rule/content + FCN, hyperparams, fixed epochs; Quality Gate vẫn so với bundle đang promote, giữ khả năng từ chối model mới và giữ promoted cũ.
- Việc chỉ Test 24 giờ cần `novel_positive_pairs` hợp lệ, nếu trống phải fail gate minh bạch; không tự loại gate. Không chạy test bằng hai ngày tương tác phía trước window không phù hợp.

## 6. P2 — Consumed policy theo family, không thêm mô hình

Hiện `recsys_vnpt/retrieval.py` có `exclude_consumed: bool = True`; code kiểm tra membership trong `consumed_map` của **interactions đang được nạp**. Điều đó có nghĩa *đang xem gần đây* và *đã từng xem bất cứ lúc nào* **khác nhau** khi dùng chế độ Prepare `recent` hoặc `inference_history_days`.

Thêm policy nhẹ, opt-in tại **tầng candidate filtering**:

| Family | Khi bật `consumed_policy="by_family"` | Ghi chú |
|---|---|---|
| Movie | Loại `content_id` đã xem theo trạng thái seen hiện có | Nếu business yêu cầu **không bao giờ gợi ý lại**, cần trạng thái seen bền vững, không chỉ recent history |
| Clip | Như Movie | Tránh lặp clip cũ |
| Music | Cho gợi ý lại, trừ khi đã nghe trong **24 giờ** trước T | Cần `last_played_at` của từng profile/content; không chỉ boolean `seen` |

- Xác định Movie/Clip/Music bằng mapping **thực tế** từ VNPT `type_id` / `content_type` đã canonicalize (kiểm tra source/fixture), không đoán `type_id` rồi hardcode sai.
- Tái sử dụng bộ lọc đang có hoặc thêm helper `allowed_by_consumption_policy(profile_id, content_id, content_family, last_seen_at, T)` để lọc trước ranking. Không chỉnh nhãn hay score GxEp.
- Chế độ `legacy` giữ hành vi exclude mọi content từng xuất hiện **trong lịch sử đã nạp**, không thay đổi mặc định.
- Nếu muốn Movie/Clip không lặp dù xem từ năm trước trong chế độ `recent`, **chỉ khi thật sự bật policy này** mới cần bổ sung `seen_content_index` compact/bền vững (profile-content dedup + timestamp), bootstrap lúc full prepare và cập nhật từ recent; không giữ toàn bộ raw history trong RAM. Có thể làm index này cùng pattern với profile registry, hoặc báo rõ **không có cam kết lifetime** cho tới khi index sẵn sàng; không tuyên bố đảm bảo nếu chỉ đọc 30 ngày.
- Test ngưỡng Music: đã nghe T−23h59m → loại; T−24h01m → được xét lại; clip/movie loại; user cold không có history vẫn có candidates; không trộn ID family. Khi filter làm thiếu quota, sử dụng content khác **chưa bị filter** từ existing retrieval, không vượt contract hoặc xuất trang không hợp lệ.

## 7. P0/P2 — Content mới: giữ cơ chế hiện có, thêm audit

Từ `BatchConfig` hiện tại, các key có sẵn: `recency_candidates_per_rule=8`, `recency_reserved_per_rule=8`, `recency_max_age_days=30`; `retrieval.py::prepare_retrieval_index()` dùng `publish_date`/`_publish_date`/`start_time` nếu có, và ưu tiên recency ở khâu candidate/reserve. `content_scorer.py` còn có thông tin tuổi nội dung qua features.

**Không thêm boost mới vào GxEp** trước khi đo. Tạo thống kê hiệu quả cho một batch inference (không cần output file thứ tư giao VNPT; lưu report nội bộ dưới work/delivery metadata):

- Có bao nhiêu content eligible mới trong 1, 7, 30 ngày tại serving cutoff T (đúng metadata publish_date, không tính tương lai).
- Trong candidate pool, top-ranked, và **cuối cùng 3 file output**: bao nhiêu unique content mới, số slot/lượt xuất hiện, tỷ lệ profile nhận được ít nhất một nội dung mới.
- Phân tách theo Movie/Clip/Music nếu có mapping chính xác; báo `publish_date_missing_or_invalid`, `not_eligible`, `no_rule_membership`, `filtered_consumed`, `ranked_out` khi việc tính nguyên nhân khả thi (không bắt phải viết tracing quá phức tạp).
- Một batch có **content mới nhưng không có interaction mới** vẫn cần được chuẩn bị catalog/served ở cutoff T. Đừng để `context.cutoff=max(interactions.create_date)` khiến content mới bị đánh giá độ tuổi sai.
- Giữ `recency_*` hiện có và layout/20-rule/page quotas. Chỉ sau khi có kết quả mới cân nhắc boost/slot guaranteed trong lần khác.

## 8. Tính đúng của config, manifest, cutoffs và resource

Các thay đổi cấu hình mới phải được nối qua **toàn bộ** các entry points cần thiết:

- `batch_contracts.py`: khai báo, validate, docs, config `unknown keys`, `page_fingerprint()` (profile policy, freshness/config liên quan page); phân biệt config nào ảnh hưởng prepared dataset và config nào chỉ ảnh hưởng inference output.
- `prepared_dataset.py`: `preparation_config()` hash `prepare_watch_mode/lookback`, profile-registry version/snapshot, label policy, windows; `load_prepared_dataset()` từ chối cache khác semantics.
- `prepare.py`, `vnpt_reader.py`: truyền selected-files/read plan; không để helper khác tự đọc full theo đường vòng.
- `pipeline_v2.py`, `temporal.py`: label cutoff + windows ở cùng T; test metadata-as-of.
- `batch_runner.py`: cohort `mapped_all`, serving cutoff, report, shard idempotency identity chứa **thực sự mọi tham số ảnh hưởng output**, không reuse shard sai.
- `serving.py`, `retrieval.py`, `orderings.py`: phục vụ cold profiles, consumed policy, fallback/recent content audit mà không đổi warm GxEp.
- Config example **mới**; không ghi đè `configs/gxep-test.json` hoặc existing sample config đang chạy tốt.

**Resource/performance:** Tránh đọc toàn bộ canonical interactions để đếm active profiles nếu không cần; không join raw history vào mọi profile ở RAM; tái sử dụng Parquet cache và chunked loaders, không thêm dependency nặng. Mapping/index trạng thái nên lưu compact Parquet; tránh scan full raw history mỗi lượt chạy.

## 9. Test bắt buộc và tiêu chí nghiệm thu

### 9.1. Unit / integration fixtures bổ sung

**A — Source selection**
1. `full` phát hiện tất cả watch file, giữ parser cũ.
2. `recent` với partition `data_date=YYYYMMDD`: chỉ đọc file từ khoảng T−N (và padding) đến T, không gọi deflate reader/cache worker cho ngày bị loại; sắp xếp mới→cũ, determinism.
3. Hỗ trợ file parquet và deflate, partition tháng / không rõ ngày theo policy; event-time trong file sai ngày và sau T bị lọc theo `create_date`, log chính xác.
4. Changing lookback/mode creates new prepared key; file unchanged hits existing per-file cache.

**B — Mapping và cohort**
5. `P_old` chỉ có lịch sử trước cửa sổ recent, `P_recent` có lịch sử mới, `P_cold` có mapping nhưng không history trong prepared window: `mapped_all` phải có cả ba; `active_mapped` chỉ lấy active như cũ. Nếu registry bootstrap chỉ từ watch thì `P_cold` có thể được tạo qua registry từ full trước đó.
6. Một username nhiều profile không bị hợp nhất; profile chưa từng xuất hiện trong nguồn profile mapping không bị bịa; mapping conflict ghi report an toàn.
7. `max_profiles=0` thực sự là all; `max_profiles=K` stable sampling; số profile/3 file khớp tuyệt đối.

**C — Cold GxEp & output**
8. Chạy `combination=GxEp` với profile có mapping nhưng không history window/không có FCN embedding: pipeline không exception/NaN, trang đúng 20 normal rule, metadata/contents hợp lệ, `pid` đúng và không có duplicate; fallback metric có dữ liệu.
9. Vẫn valid khi không có interaction mới nhưng catalog mới có content. Không dùng metadata phát hành sau cutoff.
10. Byte-level hoặc semantic regression đối với warm profiles `legacy` khi không bật flag; validate cả `f_personalized*` và grouping.

**D — Time/label/evaluation**
11. `time_train=72,time_valid=24,time_test=24` tạo 10 ngày huấn luyện + 24h test, windows không overlap; 4 cửa sổ trước test được dùng để train Rule/Content/FCN một lần.
12. Label fit kết thúc **trước test start**, chính xác với timestamp không nằm cuối ngày và DST/timezone awareness phù hợp; không dùng nhãn test để fit.
13. `--data-end-at` cũ hơn recent coverage → lỗi rõ, không leakage.
14. Quality Gate vẫn chấm trên Test, so promoted model, rejection không làm mất promoted cũ, inference tiếp tục với promoted được phép.

**E — Candidate policies/freshness**
15. Consumed legacy không đổi; optional Movie/Clip/Music policy có test tại ranh giới 24h. Nếu chưa làm persistent seen index thì kiểm thử/document giới hạn historical.
16. Report content freshness 1/7/30 ngày khớp fixture, phân biệt input catalog/candidate/output, không ép quota ở output.

### 9.2. Chạy test repo và smoke

Trước khi sửa, Codex phải khảo sát test hiện có, sau khi sửa chạy ít nhất:

```bash
python -m pytest -q \
  tests/test_vnpt_prepare_speedup.py \
  tests/test_vnpt_reader.py \
  tests/test_prepared_dataset.py \
  tests/test_canonical_temporal_v2.py \
  tests/test_temporal_sampling_v3.py \
  tests/test_batch_runner.py \
  tests/test_batch_contracts.py \
  tests/test_rule_output_retrieval_v2.py \
  tests/test_production_output.py
```

Và toàn bộ `python -m pytest -q` nếu môi trường đáp ứng dependencies; mọi test fail do môi trường/hardware phải nêu rõ chứ không gọi pass. Bổ sung test mới có tên rõ, mock dữ liệu synthetic, không phụ thuộc raw VNPT thật.

### 9.3. Câu lệnh chạy thử thực tế (manual, **không scheduler**)

Các lệnh này là **mục tiêu sau khi Codex bổ sung config mới**, không phải khẳng định config đó đã được implement:

```bash
# Nếu batch 'data' đã có _READY.json hợp lệ, giữ nguyên; nếu chưa có:
python -m recsys_vnpt.batch_cli make-ready --batch-dir data/data

# 1. Full bootstrap registry một lần (với cấu hình full-test riêng), nếu chưa có
python -m recsys_vnpt.batch_cli prepare-data --config configs/batch.gxep.flex.full-test.json --batch-id data

# 2. Prepare phạm vi recent, kiểm tra report selected partitions và mapping
python -m recsys_vnpt.batch_cli prepare-data --config configs/batch.gxep.flex.test.json --batch-id data

# 3. Retrain và test bằng Quality Gate trên prepared artifact tương ứng
python -m recsys_vnpt.batch_cli run-retrain --config configs/batch.gxep.flex.test.json --batch-id data

# 4. Inference subset đầu tiên (max_profiles=1000), output sang delivery thử nghiệm riêng
python -m recsys_vnpt.batch_cli run-inference --config configs/batch.gxep.flex.test.json --batch-id data
```

**Kiểm tra path batch:** Trong repo, `incoming_root/<batch_id>` là đường dẫn thực tế. Nếu `incoming_root="data"` và `batch_id="data"` thì `data/data` là chính xác **khi dữ liệu thật được đặt tại đó**. Không hardcode paths khác giả định.

Nếu thử `--data-end-at 2025-02-15T23:59:59+07:00` trên dữ liệu có latest 2025-02-20, Codex phải bảo đảm prepared recent window bao phủ được ngày đó; nếu không thì tạo prepared artifact phù hợp hoặc fail rõ. Không reuse model được train sau cutoff cho phép.

Sau khi smoke subset pass, copy config thành `configs/batch.gxep.flex.all-test.json` với `max_profiles=0`, **delivery_root / work_root khác nếu cần** để không vô tình publish kết quả test ít profile vào thư mục chính. Báo cáo số profile mapping, inference, warm/cold, số trang thành công và file sizes; đo prepare/read/cache time trước-và-sau bằng cùng dữ liệu, không bịa speedup.

### Tiêu chí accept cuối cùng

- **Backward compatibility:** Với toàn bộ flag mới ở default legacy, code cũ/smoke cũ vẫn chạy; output không đổi về format và hành vi cốt lõi.
- **Flexible prepare:** `full` và `recent` đều dùng được từ CLI. Recent tránh parse/decompress file lịch sử không thuộc phạm vi chọn; có logs để chứng minh.
- **No silent profile loss:** Khi đã bootstrap registry, `mapped_all` trả được `P_old` và `P_cold`, không chỉ người có history gần đây; chính xác 1 trang/profile và ba file khớp.
- **Temporal correctness:** 10d Train + 1d Test đúng, label fit động trước Test, không leakage.
- **Output validity:** GxEp được sử dụng cho warm users; cold có đường gợi ý hợp lệ từ components hiện có. Quality Gate/output validator vẫn pass trên dữ liệu hợp lệ; không tự tắt gate để qua test.
- **Report:** Có inventory selected read partitions, coverage, mapping, warm/cold count, freshness output, runtime.
- **Không scheduler; không thay model architecture.**

## 10. Kế hoạch triển khai nhỏ, có thể review từng commit

**Commit 1 — Inference cohort + cold-start + tests:** `profile_selection`, `mapped_all`, cutoff/cold scoring (nếu cần), output stats, test GxEp cold. Đây là commit **ưu tiên phải chạy được ngay** ngay cả khi Prepare vẫn full.

**Commit 2 — Flexible reader/prepare + mapping registry:** chọn partition watch mới nhất, plan metadata, cache identity, mapping persistent, tests về no-profile-loss. `full` mặc định vẫn y nguyên.

**Commit 3 — Rolling train/test + label fit:** config `72/24/24`, shared cutoff helper, test 10+1 ngày và chống leakage, Quality Gate.

**Commit 4 — Optional consumed policy + freshness audit:** candidate filter có công tắc, music 24h (nếu opt-in), đo content mới tại output; không đổi GxEp ranking; có test policy. Nếu scope/resources không đủ, hoàn thành freshness audit và hoãn persistent seen index sang bước kế tiếp, **nêu rõ giới hạn**, không đổi thành policy “lifetime” giả.

Mỗi commit nên có test pass và cập nhật README/config sample vừa đủ; tránh gom thành một refactor khổng lồ. Nếu code đã có một tính năng tương đương thì **tái sử dụng**, không tạo framework song song. Mục tiêu không phải thêm nhiều code, mà làm pipeline hiện có **linh hoạt, kiểm chứng được và tránh các sai lệch im lặng**.

---

**Phản hồi Codex bắt buộc khi hoàn thành:**
1. Diff/file list, giải thích ngắn chức năng từng thay đổi, flags mặc định và rollback.
2. Lệnh CLI copy/paste chính xác theo repo/config hiện thời.
3. Kết quả unit test + integration smoke, số mapped/warm/cold/served (nếu có data) và 3 output validations.
4. Tốc độ Prepare `full` vs `recent` hoặc ít nhất số file/partition thực sự đọc và cache hit trên cùng snapshot.
5. Những điểm chưa đạt và nguyên nhân, tuyệt đối không nhận đã chạy dữ liệu VNPT thật nếu chỉ test synthetic.
