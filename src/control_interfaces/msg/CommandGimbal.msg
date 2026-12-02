std_msgs/Header header
bool mode # 兼容字段；当前串口协议不下发
bool effort # 夹爪状态：0-张开 1-夹紧（映射到 flags.bit0）
float32 joint1
float32 joint2
float32 joint3
float32 joint4
float32 joint5
float32 joint6
float32 v_x # 兼容字段；当前串口协议不下发
float32 v_y # 兼容字段；当前串口协议不下发