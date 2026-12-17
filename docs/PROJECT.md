# RobustNav: Đặc tả project và quy trình thực hiện

## 1. Tổng quan

RobustNav là một benchmark mô phỏng cho robot hai bánh vi sai. Robot phải đi từ điểm xuất phát tới đích, tránh vật cản tĩnh, trong khi ma sát, tải trọng và nhiễu lidar khác với điều kiện thiết kế.

**Câu hỏi nghiên cứu**

1. Hiệu quả của PPO giảm bao nhiêu khi gặp điều kiện vật lý và cảm biến chưa từng thấy lúc train?
2. Domain randomization (DR) có làm mức giảm đó nhỏ đi không, và có phải trả giá ở điều kiện chuẩn không?
3. Bộ điều khiển cổ điển A* + PID, khi được cho biết bản đồ và vị trí chính xác, nhạy với thay đổi vật lý tới mức nào?

**Giả thuyết**

- H1: Tỉ lệ thành công của PPO giảm khi ra ngoài điều kiện train.
- H2: PPO + DR giảm ít hơn PPO.
- H3: PPO + DR có thể kém hơn PPO một chút ở điều kiện chuẩn.

Kết quả bác bỏ giả thuyết vẫn là kết quả hợp lệ. Không chỉnh thí nghiệm sau khi xem tập test để "ra đúng" giả thuyết.

**Ngoài phạm vi:** vật cản di động, camera, SLAM, robot thật.

## 2. Hệ thống

### 2.1 Luồng xử lý

```
Map generator -> MuJoCo env -> observation -> controller -> (v, w) -> wheel speeds -> MuJoCo
                                               |- A* + PID
                                               |- PPO
                                               |- PPO + DR
```

Cả ba phương pháp xuất cùng một lệnh `(v, w)` với cùng giới hạn, nên khác biệt nằm ở cách ra quyết định, không nằm ở phần chấp hành.

### 2.2 Robot

| Thông số | Giá trị ban đầu |
|---|---|
| Bán kính thân | 0.18 m |
| Tổng khối lượng | 5 kg |
| Bán kính bánh `r` | 0.05 m |
| Khoảng cách hai bánh `L` | 0.30 m |
| Ma sát chuẩn của sàn và bánh | trượt 0.8, `condim=3` |
| Thân | trụ, bán kính 0.18 m, cao 0.08 m, 4.6 kg, tâm cách sàn 0.09 m |
| Bánh | trụ, rộng 0.03 m, 0.15 kg mỗi bánh, `damping=0.001` |
| Vị trí bánh | tâm tại x = 0, y = ±0.15 m, z = 0.05 m; là body con của thân, khớp hinge quanh trục y |
| Bi đỡ | 2 cầu bán kính 0.02 m, 0.05 kg, tại x = +0.13 và -0.13 m, tâm z = 0.02 m (chạm sàn cùng lúc với bánh) |
| Body thân | trụ thân và hai bi đỡ là geom gắn cố định vào cùng một body: 4.6 + 2 x 0.05 = 4.7 kg |
| Ma sát bi đỡ | 0.001, `priority=1`, `condim=3` |
| Actuator | `velocity`, `kv=0.2`, `forcerange` theo mô-men tối đa, `ctrlrange` ±18 rad/s |
| Quy ước dấu | bánh quay dương thì robot tiến; `w > 0` là quay trái (ngược chiều kim đồng hồ nhìn từ trên) |
| Solver | `implicitfast`, `cone="elliptic"`, `impratio=10` |
| Mô-men tối đa mỗi bánh | 0.4 Nm |
| Vận tốc tiến | 0 đến 0.6 m/s (không lùi) |
| Vận tốc quay | -2.0 đến 2.0 rad/s |
| Bước vật lý / chu kỳ điều khiển | 0.005 s / 0.1 s (20 bước vật lý mỗi action) |

Đổi lệnh sang tốc độ bánh:

```
w_left  = (v - w * L / 2) / r
w_right = (v + w * L / 2) / r
```

Bi đỡ bắt buộc có `priority` cao hơn sàn và bánh. Nếu không, MuJoCo lấy ma sát lớn hơn giữa hai bề mặt, bi đỡ bị ghì như bánh và robot mẫu gần như không chạy được.

**Ma sát:** chỉ nhân thành phần trượt (`friction[0]`) của sàn và hai bánh. Giữ nguyên bi đỡ. Với `condim=3`, thành phần xoắn và lăn không có tác dụng.

**Tải trọng:** tải được coi là phân bố giống thân. Phần khối lượng thêm bằng `payload_frac * 5 kg`, cộng hết vào body thân (4.7 kg). Hệ số nhân `1 + payload_frac * 5.0 / 4.7` áp dụng cho cả khối lượng và quán tính của body thân, rồi gọi `mj_setConst`. Bánh không bị nhân.

`ctrlrange` ±18 rad/s là tốc độ bánh lớn nhất mà giới hạn lệnh cho phép: `(0.6 + 2.0 * 0.15) / 0.05`. Bánh nằm một phần trong thể tích thân; MuJoCo mặc định bỏ qua tiếp xúc giữa body cha và body con, nên bánh phải là body con của thân.

Giới hạn mô-men là bắt buộc. Nếu động cơ mạnh vô hạn, tải trọng gần như không ảnh hưởng và thí nghiệm mất ý nghĩa.

### 2.3 Số liệu tham khảo của mẫu robot

**Cách đo** (lấy mẫu mỗi bước vật lý 0.005 s, trên sàn trống):

- **Chuẩn bị:** 0.5 s đứng yên với lệnh (0, 0).
- **t90:** thời gian từ lệnh `v = 0.6, w = 0` tới bước đầu tiên có tốc độ dọc thân >= 0.54 m/s.
- **Quãng đường dừng:** sau 2 s chạy, từ lúc gửi lệnh (0, 0) tới khi tốc độ dọc thân có trị tuyệt đối < 5 mm/s, chiếu lên hướng ban đầu.
- **Tốc độ quay:** lệnh `v = 0.6, w = 2.0`, bỏ 1 s đầu, lấy trung bình 1 s tiếp theo.

| Điều kiện | t90 (s) | Quãng đường dừng (cm) | Tốc độ quay (rad/s) |
|---|---|---|---|
| Chuẩn | 0.180 | 5.5 | 1.48 |
| Ma sát x0.7 | 0.180 | 5.5 | 1.77 |
| Ma sát x0.4 | 0.280 | 8.6 | 1.87 |
| Ma sát x0.2 | 0.445 | 14.4 | 1.98 |
| Ma sát x1.6 | 0.180 | 5.5 | 1.08 |
| Tải +20% | 0.215 | 6.6 | 1.42 |
| Tải +40% | 0.250 | 7.7 | 1.37 |
| Ma sát x0.2 và tải +40% | 0.485 | 14.5 | 1.96 |

Đo bằng MuJoCo 4.1.0 với thông số mục 2.2. Đây là mốc kiểm tra hợp lý, **không phải mục tiêu phải khớp**, và không phải kết quả điều hướng.

**Test nên kiểm tra xu hướng:**

- Quãng đường dừng ở ma sát x0.2 ít nhất gấp đôi điều kiện chuẩn.
- Tải +40% làm t90 dài hơn chuẩn.
- Ở điều kiện chuẩn, robot vượt 0.54 m/s.

**Giải thích:** từ x0.7 trở lên, gia tốc bị giới hạn bởi mô-men (16 N / 5 kg = 3.2 m/s2), nên chạy thẳng không đổi theo ma sát. Từ x0.4 trở xuống, bánh trượt. Khi quay, bánh rộng 3 cm bị cản bởi ma sát, nên ma sát càng cao robot quay càng chậm. Vì vậy bộ điều khiển phải dùng phản hồi.

Ma sát x1.6 chỉ ảnh hưởng khi quay. Nó không nằm trong bộ điều kiện chính, nhưng có thể thêm làm điều kiện phụ.

**Hạn chế của model:** khả năng quay phụ thuộc vào hình học tiếp xúc của bánh. Bánh là hình trụ rộng 3 cm, nên MuJoCo tạo nhiều điểm tiếp xúc trên bề rộng bánh, và ma sát tại các điểm đó cản chuyển động xoay. Bánh thật có vùng tiếp xúc biến dạng và lốp mềm, nên tốc độ quay đo được ở đây (và mức thay đổi theo ma sát) là đặc trưng của model này, không phải của robot thật. Cần ghi hạn chế này trong README.

### 2.4 Bản đồ

- Phòng 8 x 8 m có tường, 6 đến 12 vật cản tròn hoặc hộp, bán kính hoặc nửa cạnh 0.2 đến 0.5 m.
- Xuất phát và đích cách nhau ít nhất 4 m, không nằm sát vật cản.
- Chỉ nhận bản đồ có đường đi trên lưới đã nới vật cản. Giai đoạn 2 kiểm tra bằng BFS với cùng quy tắc di chuyển như A* (8 hướng, không cắt góc), nên không phụ thuộc A*.
- Mỗi bản đồ sinh ra từ đúng một số nguyên `map_seed`.

**Quy ước chi tiết:**

- Phòng chiếm x, y trong [-4, 4] m, tâm trùng với sàn trong `robot.xml`.
- Hộp song song với trục tọa độ. Vật cản được phép chồng lên nhau và luôn nằm hoàn toàn trong phòng.
- Số vật cản là tham số `n_obstacles`, mặc định 6 đến 12. Đổi tham số này sẽ đổi mọi bản đồ, nên phải chốt trước khi train.
- "Không nằm sát vật cản" nghĩa là: clearance >= 0.25 m tại đúng vị trí xuất phát và đích, và ô lưới chứa chúng còn trống trên lưới đã nới. Chỉ kiểm tra tâm ô là chưa đủ, vì một điểm ở góc ô có thể gần vật cản hơn tâm ô tới 0.07 m.
- Hướng xuất phát cũng rút từ cùng `map_seed`, phân bố đều trong [-pi, pi).
- Cách sinh: với mỗi bố trí vật cản, rút lại xuất phát, đích và hướng tối đa 200 lần; hết 200 lần mới rút lại vật cản; sau 50 bố trí thì báo lỗi, nên việc sinh luôn kết thúc. Mọi lần rút lại đều dùng cùng bộ sinh ngẫu nhiên khởi tạo từ `map_seed`, nên mỗi seed vẫn cho đúng một bản đồ. Không rút lại cả bản đồ mỗi lần, vì cách đó thiên về bố trí ít hoặc nhỏ vật cản.

| Tập | `map_seed` | Dùng để |
|---|---|---|
| Train | 0 đến 999 | Train PPO |
| Validation | 10000 đến 10049 | Chỉnh PID, reward, tham số; chọn checkpoint |
| Test | 20000 đến 20099 | Chỉ chạy ở bước đánh giá cuối |

## 3. Môi trường Gymnasium

### 3.1 Observation (43 số)

| Phần | Số chiều | Chuẩn hóa |
|---|---|---|
| Lidar 360 độ, 36 tia, tầm 3 m | 36 | chia 3 |
| Khoảng cách tới đích | 1 | chia đường chéo phòng |
| sin, cos của góc lệch tới đích | 2 | sẵn trong [-1, 1] |
| v, w hiện tại | 2 | chia giá trị tối đa, cắt về [-1, 1]; v thường nằm trong [0, 1] |
| Action trước đó | 2 | sẵn trong [-1, 1] |

Dùng sin và cos thay cho góc để tránh bước nhảy tại ±180 độ. Các tia cách nhau 10 độ, nên vật cản bán kính 0.2 m chỉ chắc chắn bị ít nhất một tia chạm khi tâm cách lidar dưới khoảng 2.3 m. Đây là hạn chế chấp nhận được và cần ghi trong README. Cộng nhiễu lidar theo mét, rồi mới cắt về [0, 3] và chuẩn hóa.

**Quy ước lidar:**

- Tia luôn nằm ngang, kể cả khi thân robot bị nghiêng; gốc tia là tâm thân (cách sàn 0.09 m). Tia 0 hướng về phía trước, các tia tiếp theo đi ngược chiều kim đồng hồ.
- `scan()` cần MuJoCo đã đặt vị trí tường và vật cản: sau mỗi lần reset phải gọi `mj_forward` trước khi đo. Nếu không, khoảng cách sai mà không báo lỗi.
- Hàm thêm nhiễu luôn rút số ngẫu nhiên, kể cả khi độ lệch chuẩn bằng 0, nên bộ sinh ngẫu nhiên tiến như nhau ở mọi mức nhiễu.
- Tia không chạm gì (trả về 3.0) cũng được cộng nhiễu trước khi cắt, nên có thể đọc thấp hơn 3.0 một chút.

### 3.2 Action

Vector `a` gồm 2 số trong [-1, 1]:

```
v = 0.6 * (a[0] + 1) / 2
w = 2.0 * a[1]
```

### 3.3 Reward ban đầu

| Thành phần | Giá trị |
|---|---|
| Tiến gần đích | `+1.0 * (d_prev - d_now)` |
| Tới đích | +10 |
| Va chạm | -10 |
| Mỗi bước | -0.01 |

Với 400 bước, phạt thời gian tối đa là -4, nhẹ hơn một lần va chạm. Nhờ vậy policy không có lợi khi cố tình đâm để kết thúc sớm.

### 3.4 Kết thúc episode

- **Tới đích:** cách đích dưới 0.3 m, `terminated=True`.
- **Va chạm:** bất kỳ phần nào của robot (thân, bánh, bi đỡ) chạm tường hay vật cản, `terminated=True`. Tiếp xúc với sàn không tính.
- **Hết giờ:** 400 bước (40 s), `truncated=True`.

Không gộp hết giờ vào `terminated`, vì PPO xử lý hai trường hợp khác nhau khi ước lượng giá trị.

## 4. Ba phương pháp

### 4.1 A* + PID

1. Chuyển bản đồ thành lưới ô 0.1 m.
2. Nới vật cản thêm 0.25 m (bán kính robot 0.18 m cộng biên an toàn 0.07 m).
3. Chạy A* 8 hướng với `heapq`, heuristic octile, không cắt góc vật cản.
4. Chọn điểm phía trước trên đường đi, cách robot khoảng 0.4 m.
5. PID trên góc lệch cho ra `w`; `v = 0.6 * max(0, cos(góc lệch))`, giảm tốc khi gần đích.

Cần có: đưa góc về [-pi, pi], chặn tích phân (anti-windup), giới hạn output. Chỉnh PID trên tập validation ở điều kiện chuẩn, rồi giữ nguyên.

### 4.2 PPO

Dùng Stable-Baselines3 với `MlpPolicy`, train ở điều kiện chuẩn. Cấu hình khởi điểm:

| Tham số | Giá trị |
|---|---|
| Số môi trường song song | 8 |
| `n_steps` / `batch_size` | 1024 / 256 |
| `learning_rate` | 3e-4 |
| `gamma` / `gae_lambda` | 0.995 / 0.95 |
| Mạng | 2 lớp, mỗi lớp 128 |
| Tổng số bước | Bắt đầu 2 triệu, chỉnh theo learning curve |

### 4.3 PPO + DR

Giống hệt PPO về mạng, tham số và số bước. Khác biệt duy nhất: đầu mỗi episode lấy ngẫu nhiên đều ba yếu tố trong khoảng train ở mục 5.1.

### 4.4 Giới hạn của phép so sánh

- A* + PID biết toàn bộ bản đồ và vị trí thật, nên là **privileged baseline**.
- PPO chỉ thấy lidar cục bộ, nhưng vẫn nhận khoảng cách và hướng thật tới đích.
- A* + PID **không dùng lidar**, nên nhiễu lidar không ảnh hưởng tới nó. Trong bảng kết quả ghi "N/A", không ghi là "bền với nhiễu".
- So sánh sạch nhất là **PPO với PPO + DR**. A* + PID là mốc tham chiếu về thay đổi vật lý.

### 4.5 Baseline đi thẳng tới đích và độ khó bản đồ

**Baseline đi thẳng tới đích** (làm ở Giai đoạn 3): dùng đúng PID và bộ bám của A* + PID, nhưng điểm cần bám luôn là đích, không có A*. Baseline này không né vật cản. Tỉ lệ thành công của nó cho biết bao nhiêu bản đồ giải được mà không cần lập kế hoạch đường đi. Nếu tỉ lệ này cao, bản đồ quá dễ và phép so sánh các phương pháp mất ý nghĩa. `scripts/map_stats.py` đếm trên tập validation số bản đồ mà đường thẳng từ xuất phát tới đích giữ clearance >= 0.18 m.

**Độ khó bản đồ** (ví dụ `n_obstacles`) được chốt trên tập validation, dựa trên baseline đi thẳng và A* + PID, **trước khi train PPO**. Sau đó giữ nguyên. Không đổi độ khó sau khi đã thấy kết quả PPO hay tập test.

## 5. Thí nghiệm

### 5.1 Yếu tố thay đổi

| Yếu tố | Chuẩn | Khoảng train DR | Test ngoài khoảng |
|---|---|---|---|
| Ma sát (hệ số nhân) | 1.0 | 0.7 đến 1.3 | 0.4 và 0.2 |
| Tải thêm (% tổng khối lượng) | 0 | 0 đến 20 | 40 |
| Nhiễu lidar (độ lệch chuẩn) | 0 | 0 đến 2 cm | 5 cm |

### 5.2 Điều kiện đánh giá

| Mã | Ma sát | Tải | Nhiễu | A* + PID |
|---|---|---|---|---|
| C0 | 1.0 | 0 | 0 | Chạy |
| C1 | 0.4 | 0 | 0 | Chạy |
| C2 | 0.2 | 0 | 0 | Chạy |
| C3 | 1.0 | +40% | 0 | Chạy |
| C4 | 1.0 | 0 | 5 cm | N/A |
| C5 | 0.2 | +40% | 5 cm | Chạy; nhiễu không có tác dụng |

Mỗi điều kiện chạy trên cùng 100 bản đồ test. Với 3 training seed, tổng cộng là 3600 episode RL (2 phương pháp x 3 seed x 6 điều kiện x 100) và 500 episode A* + PID. Nếu đủ thời gian, tăng lên 5 seed.

### 5.3 Chỉ số

| Chỉ số | Cách tính |
|---|---|
| Success rate (SR) | Số lần tới đích / tổng episode |
| Collision rate | Số lần va chạm / tổng episode |
| Timeout rate | Số lần hết giờ / tổng episode |
| Time to goal | Trung vị, chỉ trên episode thành công |
| **Mức giảm** | `SR(C0) - SR(Ci)`, tính bằng điểm phần trăm |

Ba tỉ lệ đầu phải cộng lại bằng 1. Time to goal chỉ tính ca thành công nên có thể gây hiểu nhầm; luôn đặt cạnh success rate.

### 5.4 Quy tắc thống kê

- Với RL, tính SR cho từng training seed trước, rồi báo cáo trung bình và độ lệch giữa các seed. Không gộp mọi episode thành một mẫu lớn.
- Vẽ cả điểm của từng seed vì số seed ít.
- Với 100 episode, sai số chuẩn của một tỉ lệ gần 50% là khoảng 5 điểm phần trăm. Không kết luận từ chênh lệch vài điểm.
- Dùng checkpoint được chọn trên validation. Chạy test một lần ở cuối.

## 6. Cấu trúc repo

```
robustnav/
├── CLAUDE.md
├── README.md
├── RESEARCH_LOG.md
├── pyproject.toml
├── .github/workflows/ci.yml
├── docs/PROJECT.md
├── configs/            # env.yaml, ppo.yaml, ppo_dr.yaml, eval.yaml
├── src/robustnav/
│   ├── envs/           # nav_env.py, robot.xml, robot.py, maps.py, scene.py, lidar.py, perturb.py
│   ├── control/        # astar.py, pid.py, follower.py
│   ├── rl/             # train.py, policy.py
│   └── eval/           # run.py, metrics.py, plots.py
├── scripts/            # kinematics_check.py: đo bảng mục 2.3; map_stats.py: thống kê bản đồ validation; plot_lidar.py: hình tia lidar; random_policy.py: chạy policy ngẫu nhiên, ghi CSV và hình đường đi; topdown_svg.py: vẽ bản đồ dạng SVG; run_classical.py: chạy A* + PID trên bản đồ train, ghi CSV và hình đường đi
├── tests/
└── results/            # CSV và hình; không commit checkpoint lớn
```

Mỗi dòng CSV là một episode:

```
method,train_seed,condition,friction_scale,payload_frac,lidar_std_m,map_seed,outcome,steps,time_s,path_length_m,git_commit
```

## 7. Quy trình thực hiện

Mỗi giai đoạn là một hoặc vài pull request. Chưa đạt điều kiện hoàn thành thì chưa sang giai đoạn sau.

### Giai đoạn 1: Nền tảng

1. Tạo repo, `pyproject.toml`, pytest, ruff, CI.
2. Viết `robot.xml`; cho robot chạy thẳng, dừng, quay.
3. Viết `perturb.py` để đổi ma sát và tải.
4. Lặp lại bảng ở mục 2.3 trên model của bạn.

**Hoàn thành khi:** CI xanh, và ba test xu hướng ở mục 2.3 đều qua (quãng đường dừng ở ma sát x0.2 ít nhất gấp đôi chuẩn; tải +40% làm t90 dài hơn; robot vượt 0.54 m/s ở điều kiện chuẩn).

**Lỗi dễ gặp**

- Bi đỡ không có `priority` cao hơn. Viết test: robot phải đạt 0.54 m/s ở điều kiện chuẩn.
- Chỉ đổi ma sát của bánh. Mặc định MuJoCo lấy giá trị **lớn hơn** giữa hai bề mặt tiếp xúc, nên phải đổi cả sàn lẫn bánh. Khi chạy thử, chỉ đổi bánh xuống x0.4 cho kết quả y hệt điều kiện chuẩn.
- Nhân dồn ma sát hoặc khối lượng qua các lần reset. Luôn tính từ giá trị gốc đã lưu.
- Đổi khối lượng mà quên quán tính. Đổi cả hai rồi gọi `mj_setConst`.

### Giai đoạn 2: Môi trường

1. Sinh bản đồ theo seed.
2. Thêm lidar, va chạm, reward, điều kiện kết thúc.
3. Chạy `check_env` của Gymnasium (`gymnasium.utils.env_checker`). Giai đoạn này chưa cài Stable-Baselines3 và torch; `check_env` của Stable-Baselines3 chạy ở Giai đoạn 4.
4. Quay video policy ngẫu nhiên để kiểm tra bằng mắt. **Hoãn tới sau PR 9** (chỉnh A* + PID trên validation), làm trong một PR riêng. Trong lúc chờ, `scripts/random_policy.py` ghi CSV các thành phần reward và hình SVG đường đi.

**Hoàn thành khi:** cùng seed và cùng chuỗi action cho cùng quỹ đạo; toàn bộ test qua.

**Lỗi dễ gặp:** tia lidar chạm chính thân robot; va chạm với sàn bị tính là thất bại.

### Giai đoạn 3: A* + PID và bộ đánh giá

1. Viết A* trên lưới thuần Python, test độc lập với MuJoCo.
2. Viết PID và bộ bám đường, test trên đường thẳng rồi đường cong.
3. Viết bộ đánh giá ghi CSV.
4. Chỉnh PID trên validation.

**Hoàn thành khi:** SR trên validation ở C0 đạt ít nhất 95%. Nếu thấp hơn, xem video các ca lỗi trước khi chỉnh tham số.

**Mốc an toàn:** tới đây đã có một project hoàn chỉnh để nộp.

### Giai đoạn 4: PPO

1. Cài Stable-Baselines3 và torch, chạy `check_env` của Stable-Baselines3 trên env.
2. Chạy thử ngắn để chắc rằng train, lưu và nạp model hoạt động.
3. Train trên phòng trống.
4. Thêm vật cản.
5. Train đủ các seed và chọn checkpoint trên validation.

**Hoàn thành khi:** PPO vượt xa policy ngẫu nhiên và learning curve đã phẳng.

| Triệu chứng | Kiểm tra trước |
|---|---|
| Robot đứng yên | Tỉ lệ giữa reward tiến gần và phạt va chạm |
| Robot xoay tròn | Dấu của góc lệch, hướng bánh trái và phải |
| Reward tăng, SR không tăng | Policy đang khai thác reward; xem video |
| Tốt lúc train, kém lúc đánh giá | Khác chuẩn hóa observation hoặc khác chế độ deterministic |

### Giai đoạn 5: Domain randomization

1. Bật ngẫu nhiên hóa lúc reset, ghi giá trị đã lấy vào `info`.
2. Vẽ histogram để xác nhận đúng khoảng.
3. Train cùng số seed và số bước như PPO.

**Hoàn thành khi:** config của hai phương pháp chỉ khác phần randomization.

### Giai đoạn 6: Đánh giá cuối

1. Đóng băng code và config, gắn Git tag.
2. Chạy toàn bộ điều kiện trên tập test.
3. Sinh bảng và biểu đồ từ CSV, không nhập số bằng tay.
4. Xem video ít nhất 20 ca lỗi và phân loại nguyên nhân.

**Hoàn thành khi:** một lệnh tạo lại được toàn bộ bảng và hình từ CSV.

### Giai đoạn 7: Công bố

1. README tiếng Anh: vấn đề, phương pháp, cách chạy lại, kết quả, hạn chế.
2. Video 1 đến 2 phút, có cả ca thành công và thất bại.
3. Ghi rõ phần tự viết, phần dùng thư viện và cách đã dùng công cụ AI.
4. Nhờ một người khác clone và chạy theo README.

## 8. Danh sách test

| Module | Test |
|---|---|
| Map | Cùng seed cho cùng bản đồ; luôn có đường đi; ba tập không trùng seed |
| A* | Không có đường; xuất phát trùng đích; chi phí tối ưu trên lưới nhỏ; không cắt góc |
| PID | Đưa góc về đúng khoảng; tích phân không vượt chặn; output trong giới hạn |
| Lidar | Khoảng cách đúng với tường đã biết; không chạm thân robot |
| Env | Seed lặp lại được; đúng `terminated` và `truncated`; va chạm nhận đúng vật |
| Perturb | Reset nhiều lần không cộng dồn; đổi cả sàn và bánh |
| Metrics | Ba tỉ lệ cộng bằng 1; kết quả đúng trên CSV nhỏ tính tay |

## 9. Quy trình cho mỗi thay đổi

1. Mở issue: mục tiêu và điều kiện hoàn thành.
2. Tạo nhánh, ví dụ `feat/astar`.
3. Viết test, rồi viết code.
4. Chạy pytest và ruff.
5. Ghi `RESEARCH_LOG.md` nếu là thí nghiệm.
6. Mở pull request, tự review từng dòng, rồi merge.

Mẫu research log:

```markdown
## YYYY-MM-DD: <tên thí nghiệm>
- Hypothesis:
- Change (chỉ một thay đổi):
- Command / config / commit:
- Result (số liệu, link hình):
- Interpretation:
- Next step:
```

## 10. Rủi ro và cách cắt giảm

| Rủi ro | Cách xử lý |
|---|---|
| PPO không học được vật cản | Giảm còn 3 đến 5 vật cản và ghi rõ trong README |
| Train quá lâu | Dùng 3 seed; không cắt số bản đồ test |
| Mọi phương pháp đều gần 100% | Giảm khoảng hở giữa vật cản, chỉnh trên validation |
| DR không giúp ích | Báo cáo đúng như vậy, phân tích ca lỗi |
| Hết thời gian | Nộp giai đoạn 1 đến 3 và 7, đánh giá riêng A* + PID |

## 11. Câu hỏi phỏng vấn cần trả lời được

1. Vì sao heuristic octile phù hợp với A* 8 hướng?
2. Vì sao phải tách `terminated` và `truncated`?
3. Reward có thể bị khai thác như thế nào?
4. Vì sao so sánh A* với PPO không hoàn toàn công bằng?
5. Vì sao phải tách validation và test?
6. Vì sao cần nhiều training seed?
7. Nếu đưa lên robot thật, điều gì sẽ hỏng trước?
8. Phần nào bạn tự viết, phần nào là thư viện?

## 12. Mở rộng

Chỉ làm khi xong giai đoạn 7, theo thứ tự:

1. Thêm nhiễu vị trí cho cả ba phương pháp.
2. Viết lại A* bằng C++ và so tốc độ với Python.
3. Bọc bộ điều khiển thành node ROS 2.
4. Chuyển phần PPO sang Isaac Lab.