Path Planner 启动说明

解压后，在 AGV_Path_Planner/configs/runtime_config.json 中修改现场 IP、端口和 allowedAreaTypes。

在 VS Code 终端进入 AGV_Path_Planner 目录，启动接口：
cd rds_http_interface_package
py -m uvicorn interface_server:app --host 0.0.0.0 --port 8011

如果在配置文件中修改了 listenHost 或 listenPort，请同步修改命令中的 --host 或 --port。
