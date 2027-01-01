# ir-sim-usv

WAM-V 无人船仿真（基于 [IR-SIM](https://github.com/hanruihua/ir-sim)）。浪扰动是 Python 重写的 ASVLite 线性 Froude-Krylov 场，挂在 `world` 上，按船位查询。

场景 YAML 都在 `usage/27usv_world/`。换船、开浪、开雷达**只改 YAML**，Fossen `M/C/D` 公式不用动。

<a id="native-usv"></a>
## 可选 C++ 后端 · Fossen 三自由度无人艇

仅使用原 Python 仿真时，直接跳到[运行](#运行)。需要 C++ 加速时，安装本仓库和 [usv-sim-core v1.1.0](https://github.com/CRobot7/usv-sim-core/releases/tag/v1.1.0)。使用 Python 3.10+ 的独立虚拟环境，以下命令在同一环境中执行。若从 GitHub 下载了本仓库的 ZIP，解压后进入根目录，从第三条命令开始。

~~~sh
git clone https://github.com/CRobot7/ir-sim-usv.git
cd ir-sim-usv
python -m pip install .
~~~

按平台**任选一条**安装内核。Windows 使用 64 位 Python，Linux 包在 Ubuntu 24.04 x86-64 上构建。其他 Linux 发行版若提示 GLIBC 版本不兼容，请用本机 C++17 编译器从源码安装。

~~~sh
# Windows x64
python -m pip install https://github.com/CRobot7/usv-sim-core/releases/download/v1.1.0/usv_sim_core-1.1.0-py3-none-win_amd64.whl

# Linux x86-64
python -m pip install https://github.com/CRobot7/usv-sim-core/releases/download/v1.1.0/usv_sim_core-1.1.0-py3-none-linux_x86_64.whl

# 从源码编译
python -m pip install https://github.com/CRobot7/usv-sim-core/archive/refs/tags/v1.1.0.zip
~~~

在本仓库根目录执行无窗口自检，无需 GPU、Unity 或键盘依赖。

~~~sh
python usage/27usv_world/wamv16_native.py
~~~

看到 `native OK | steps=100 | lidar beams= 180` 表示 100 步状态与 C++ 预测一致，并且雷达可用。完整配置见 [wamv16_native.yaml](usage/27usv_world/wamv16_native.yaml)。已有场景只需在 `robot.kinematics` 下设置 `backend: native`，保留原有状态、推力和传感器配置。

~~~yaml
world:
  step_time: 0.05
  wave: {Hs: 0.20, Tp: 5.0, heading: 0.0, n_freq: 20, n_dir: 10, seed: 7}
robot:
  kinematics: {name: usv, vessel: wamv16, backend: native}
~~~

- **时钟与计算**　正常内部步进时只调用 `env.step(...)`。IR-SIM 根据 YAML 一次生成波浪分量。C++ 使用当前仿真时刻计算波浪力、力矩、双推进器限幅及三自由度积分，并提供波面高度。IR-SIM 继续管理控制、碰撞、传感器和显示。删除整个 `world.wave` 块即可切换静水。
- **如何读数**　`env.robot.kf.tau_env` 为最近一次积分使用的体轴波浪载荷，静水为 `None`。`env.wave_wrench()` 在当前艇态和时刻重新查询，静水返回零。`env.wave.elevation(x,y,t)` 查询波高，仅在有波浪场时使用。禁止重复叠加波浪载荷。
- **多艇与回放**　同一场景可混用两种后端。启用原生船时，共用波浪场的波高由 C++ 查询，Python 船仍按原算法计算受力。长时间带浪开环对微小误差敏感，跨端回放请共享同一份时间和状态，避免两端独立积分。外部步进模式仍由外部写入状态。
- **适用范围**　默认使用 Python。仅显式启用 `backend: native` 时需要安装 v1.1.0。旧版 1.0 用户请按上面的命令升级。其他运动模型无需安装本库。

### 用同一份 YAML 切换船型

`vessel` 可选 `wamv`（WAM-V14）、`wamv16`（默认 400 kg）或 `monohull`。也可复制[自定义船型示例](usage/27usv_world/custom_boat.yaml)，从仓库根目录运行时把场景里的 `robot.kinematics` 一行换成下面这行。

~~~yaml
  kinematics: {name: usv, vessel: usage/27usv_world/custom_boat.yaml, backend: native}
~~~

路径相对于程序工作目录，也可用绝对路径。示例参数仅供演示。按实船标定几何尺寸、载重、水动力系数、波浪采样点和推力上下限。修改后重新创建环境，无需重新编译。两个后端共用 IR-SIM 的参数解析。运行中用 `env.robot.kf.set_payload(kg)` 或 `set_displacement(kg)` 更新时，仍按船型原有规则处理载重上限和吃水。

仅适用于现有 Fossen 三自由度、双推进器模型。新增运动方程、自由度或推进器布局仍需扩展代码。

## 运行

```powershell
conda activate irsim
pip install -e ".[keyboard]"
cd usage/27usv_world
python usv_world.py          # USV14 双体
python wamv16_world.py       # WAM-V 16，可倒车
python monohull_world.py     # 单体演示
```

- `W` / `A` `D`：前进 / 差速转向
- `S`：仅当该船 `twj_min < 0` 时倒车（默认 `wamv` 不能反推）
- 脚本给推力：`env.step([150.0, 150.0])`，单位牛顿，不是 m/s

## 换船型

场景里只改 `robot.kinematics.vessel`，并让推力限幅跟这艘船的 yaml 一致。不写 `robot.shape` 时，顶视外形由 `irsim/vessels/<name>.yaml` 的 `hull.type` 生成。

| `vessel` | 文件 | 外形 | 推力盒 [N] |
|---|---|---|---|
| `wamv` | `irsim/vessels/wamv.yaml` | 双体 4.29 m | `[0, 204]` |
| `wamv16` | `irsim/vessels/wamv16.yaml` | 双体 5.0 m | `[-500, 1000]` |
| `monohull` | `irsim/vessels/monohull.yaml` | 单体 3.0 m | `[0, 40]` |

```yaml
robot:
  kinematics:
    name: usv
    vessel: wamv16          # 换成 wamv / wamv16 / monohull
    payload: 0.0            # 仅 wamv（USV14）有效；其它船 P_full=0
  # 不要手写 shape，否则外形不跟船走
  vel_min: [-500, -500]     # 与 actuators.twj_min 一致；省略则从 vessel 读
  vel_max: [1000, 1000]     # 与 actuators.twj_max 一致
gui:
  keyboard:
    key_lv_max: 1000.0      # 键盘 W/S 上限，跟 vel_max 同量纲 [N]
    key_ang_max: 1000.0
```

加一艘新船：复制 `irsim/vessels/wamv.yaml`，改 `geometry` / `load` / `hydro` / `hull.type` / `actuators.twj_min|twj_max`，场景里 `vessel:` 写成新文件名（不要后缀）。

- `hull.type: catamaran`：两根浮体 + 横梁
- `hull.type: monohull`：一块尖艏船体（`board` 当作单体）
- `hydro.recipe: klinger2017`：USV14 查表；其它船用 `hydro.coeffs` 填满 Fossen 系数

## 海浪：物理 vs 画面

**有没有浪**看有没有 `world.wave` 整块；**画不画水面**看 `world.plot.show_wave`。

```yaml
world:
  wave:                     # 删掉整个 wave: 块 = 无浪、无浪力
    Hs: 0.20                # 有义波高 [m]；Douglas 2 级。Hs=0.6 对 4 m 船太大
    Tp: 5.0                 # 谱峰周期 [s]
    heading: 0.0            # 浪向 [rad]，0 = +x
    n_freq: 20
    n_dir: 10
    seed: 0
  plot:
    show_wave: true         # false = 仍有浪力，只是不画高程图
    wave_cmap: ocean
    wave_alpha: 0.75
    wave_resolution: 1.0    # 网格 [m]
```

代码里读当前体轴浪力：

```python
tau = env.wave_wrench(env.robot)  # [X, Y, N]，单位 N / N / N·m；无浪则全 0
```

## 雷达：计算 vs 画面

**有没有雷达**看 `robot.sensors` 里有没有 `lidar2d`；**画不画射线**看 `robot.plot.show_sensor`。

```yaml
robot:
  sensors:
    - name: lidar2d
      range_min: 0.2
      range_max: 20.0
      angle_range: 6.28318530718   # 2π，360°
      number: 180
      noise: false
      offset: [0, 0, 0]            # 相对 CG [x, y, theta]
      plot:
        alpha: 0.35
  plot:
    show_sensor: true              # false = 不画射线，ranges 仍在算
```

多船场景默认没挂雷达。读扫描：

```python
scan = env.get_lidar_scan(0)  # dict: ranges, valid, angle_min, ...
pts = env.robot.get_lidar_points()  # (2, N) 世界系
```

`show_sensor: false` 只关图；要关掉雷达本身，删掉 `sensors` 里那一项。

## MAPPO / 训练接口

`irsim.make`、`step` 动作量纲、状态与雷达字段见 [PROJECT_MANIFEST.md](PROJECT_MANIFEST.md)。仿真器没有 `get_obs()`，`env.step()` 不返回 reward。
