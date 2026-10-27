# 本机运行环境与自动化验证

该工程使用项目目录中的 `.venv` 虚拟环境，Python 3.13。`.venv` 不纳入 Git，clone / pull 不会安装 Python 或依赖；新电脑需要在首次启动时准备环境。`requirements.lock.txt` 记录依赖版本，不代表本机已经安装。

## 启动服务

直接双击工程根目录中的 `start_path_planner.bat`。它会自动切换到工程目录，先运行 `setup_environment.ps1`，再用项目 `.venv` 启动服务，无需手动激活环境。

首次启动优先使用 `py -3.13` 创建环境；如果没有可用的 Python 3.13，但已安装 `uv`，则由 uv 自动下载 Python 3.13.7 到项目 `.runtime`，再创建 `.venv`。两者都不可用时，会明确提示安装 Python 3.13（包含 py launcher）或 uv。首次下载需要网络及磁盘空间。Python 可从 https://www.python.org/downloads/windows/ 获取，uv 安装说明见 https://docs.astral.sh/uv/getting-started/installation/ 。

环境创建后按 `requirements.lock.txt` 安装依赖并执行 `pip check`，仅成功后记录锁文件摘要。后续启动且锁文件未变时跳过安装；锁文件更新或安装中断后会重新安装。已有但不完整或版本错误的 `.venv` 会提示先移走该目录，避免自动覆盖。网络失败会显示下载错误，恢复网络后再次双击即可重试。若依赖被手动更改，可显式运行 `.\.venv\Scripts\python.exe -m pip install -r requirements.lock.txt` 修复。

窗口显示安装与运行日志；按 Ctrl+C 停止，关闭窗口也会结束前台服务。环境准备、配置或启动失败时显示错误并保留窗口。`.runtime` 与 `.venv` 均被 Git 忽略；不要将它们复制到其他路径或电脑，应该在目标目录重新创建。

批处理优先使用已安装的 PowerShell 7，否则使用 Windows 自带的 PowerShell。PATH、UTF-8 和 ExecutionPolicy Bypass 仅用于启动进程，不修改系统设置。

在 PowerShell 中也可以先准备环境，再运行启动脚本（它固定使用项目解释器）：

```powershell
Set-Location D:\Project\AGV_Path_Planner
.\setup_environment.ps1
.\start_path_planner.ps1
```

启动脚本会从 `configs\runtime_config.json` 读取监听地址、端口、RDS 与 PusherGo 地址。环境准备不会修改这些连接配置、全局 Python 或系统 PATH。

不激活虚拟环境时，可直接调用项目解释器。下面的监听参数与当前配置一致；修改配置后需要同步更新参数：

```powershell
Set-Location D:\Project\AGV_Path_Planner
.\.venv\Scripts\python.exe -m uvicorn rds_http_interface_package.interface_server:app --app-dir .\rds_http_interface_package --host 0.0.0.0 --port 8011
```

## 运行自动化测试

```powershell
Set-Location D:\Project\AGV_Path_Planner
.\run_tests.ps1
```

该脚本固定使用 `.venv`，无需激活环境，依次执行 `pip check` 和 Python 标准库 `unittest`。任何失败都会使脚本报错；测试输出保存在 `.test_artifacts\test-report-*.txt`，服务与算法日志也保存在 `.test_artifacts`。

测试覆盖依赖版本与导入、FFmpeg、源码语法、运行配置、最短路径/单向边/禁用节点、规划结果契约、跨组电梯虚拟边、跨分组同名站点、实时快照版本与过期语义、HTTP 校验、服务生命周期，以及真实 Uvicorn + 本地模拟 RDS/PusherGo 的 WebSocket 订阅、主动规划、ACK 和 HTTP 结果回调。其中 Windows 启动测试验证缺少准备脚本、环境准备失败阻止启动、缺少锁文件、保留不完整环境、解释器选择/失败退出码，以及从其他目录实际启动服务。测试使用动态回环端口，不向现场服务发送业务请求；临时服务在测试结束时停止。

## Windows 独立打包

双击 `build_windows.bat`，或在 PowerShell 中运行：

```powershell
.\packaging\build_windows.ps1
```

构建机需要 Python 3.13（包含 `py` launcher）和首次安装依赖所需的网络。脚本在 `%LOCALAPPDATA%\AGV_Path_Planner\build-venv` 中建立隔离打包环境，按锁文件安装依赖及 PyInstaller，不修改项目 `.venv`。打包始终使用当前检出的分支源码；本分支的寻路、冲突、重规划和 RMS 转换逻辑保持独立。

输出为 `D:\Deploy\AGV_Path_Planner` 文件夹和 `D:\Deploy\AGV_Path_Planner_Windows.zip`。构建过程会执行仅使用回环地址的 EXE 健康检查，通过后再发布；旧输出移入 `D:\Deploy\archive`。构建失败时检查控制台信息，发布阶段会尝试恢复已归档的旧输出。

可指定其他交付目录和打包环境，便于隔离验证：

```powershell
.\packaging\build_windows.ps1 -DeployRoot D:\Temp\PlannerBuild -BuilderDir D:\Temp\PlannerBuilder
```

部署时复制整个输出文件夹，在目标电脑上编辑 `configs\runtime_config.json`，再启动 `AGV_Path_Planner.exe`。目标电脑无需安装 Python；不要只复制 EXE。配置文件保留在 EXE 旁的 `configs`，日志写入 `logs`。当前交付为 Windows 64 位前台控制台程序，按 Ctrl+C 停止，未注册 Windows 服务。

## 重建环境

`requirements.lock.txt` 记录本次已验证的全部直接和间接依赖版本。它是 Python 3.13 / Windows 下的 pip 版本快照，不包含文件哈希或跨平台解析结果。

在尚未创建 `.venv` 的新工程副本中执行（自动选择 py 或 uv）：

```powershell
.\setup_environment.ps1
.\run_tests.ps1
```

## 验证范围

本地自动化测试通过不代表现场联调完成。上一次探测时，`192.168.6.228:8091` 与 `192.168.6.228:7003` 均拒绝 TCP 连接，真实服务的认证、协议版本、现场地图、多车冲突场景和长时间稳定运行仍需在服务就绪后验证。

本次测试有非阻断的弃用提示：工程使用的 FastAPI `on_event`，以及 Starlette TestClient 对 HTTPX 的支持。当前测试与运行启动均通过；升级依赖时应重新运行测试。
