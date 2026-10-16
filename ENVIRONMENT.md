# 本机运行环境与自动化验证

该工程使用项目目录中的 `.venv` 虚拟环境，Python 3.13.7。项目两个 requirements 文件中的全部依赖均已安装；未修改全局 Python、Anaconda、系统 PATH 或现场连接配置。

## 启动服务

直接双击工程根目录中的 `start_path_planner.bat`。它会自动切换到工程目录、选用项目 `.venv` 并调用已有 PowerShell 启动脚本，无需手动激活环境。窗口显示运行日志；按 Ctrl+C 停止，关闭窗口也会结束前台服务。缺少环境、配置或启动失败时会显示错误并保留窗口。

批处理优先使用已安装的 PowerShell 7，否则使用 Windows 自带的 PowerShell。PATH、UTF-8 和 ExecutionPolicy Bypass 仅用于启动进程，不修改系统设置。

在 PowerShell 中进入工程目录，激活项目环境后运行已有启动脚本：

```powershell
Set-Location D:\Project\AGV_Path_Planner
.\.venv\Scripts\Activate.ps1
.\start_path_planner.ps1
```

启动脚本会从 `configs\runtime_config.json` 读取监听地址、端口、RDS 与 PusherGo 地址。在未激活该环境的终端中，`py` 默认使用的全局 Python 仍然缺少部分工程依赖。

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

25 项测试覆盖依赖版本与导入、FFmpeg、源码语法、运行配置、最短路径/单向边/禁用节点、规划结果契约、实时快照版本与过期语义、HTTP 校验、服务生命周期，以及真实 Uvicorn + 本地模拟 RDS/PusherGo 的 WebSocket 订阅、主动规划、ACK 和 HTTP 结果回调。其中 3 项 Windows 批处理测试验证缺环境提示、解释器选择/失败退出码，以及从其他目录实际启动服务。测试使用动态回环端口，不向现场服务发送业务请求；临时服务在测试结束时停止。

## 重建环境

`requirements.lock.txt` 记录本次已验证的全部直接和间接依赖版本。它是 Python 3.13 / Windows 下的 pip 版本快照，不包含文件哈希或跨平台解析结果。

在尚未创建 `.venv` 的新工程副本中执行：

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.lock.txt
.\run_tests.ps1
```

## 验证范围

本地自动化测试通过不代表现场联调完成。上一次探测时，`192.168.6.228:8091` 与 `192.168.6.228:7003` 均拒绝 TCP 连接，真实服务的认证、协议版本、现场地图、多车冲突场景和长时间稳定运行仍需在服务就绪后验证。

本次测试有非阻断的弃用提示：工程使用的 FastAPI `on_event`，以及 Starlette TestClient 对 HTTPX 的支持。当前测试与运行启动均通过；升级依赖时应重新运行测试。
