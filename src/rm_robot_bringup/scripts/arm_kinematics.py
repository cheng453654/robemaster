#!/usr/bin/python3
"""rm_robot 的运动学公共部分：关节表、KDL 链、姿态构造函数。

grasp_demo.py（自动演示）和 arm_gui.py（手动控制面板）都用这里的同一份
参数，改 urdf/arm.urdf.xacro 时只需要对着这一个文件核对，不会两边各改各的。

所有角度单位 rad，长度单位 m。
"""

import math

import PyKDL as kdl

# ---------------------------------------------------------------------------
# 机械臂运动学参数（与 rm_robot_description/urdf/arm.urdf.xacro 一致）
# name, xyz, rpy, axis, (lower, upper)
# 新版 6 轴 URDF 的 origin rpy 都是 0，关节轴由 axis 字段给出。
# 限位用固件 / 标准 URDF 的软限位：joint1/4/6 ±2π，joint2 ±1.7，
# joint3 [-2.9,0.7]，joint5 [-2.1,2.0]。
# 另外固件还有联合限位：joint2 + joint3 ∈ [-4.6, -π/2]。
ARM_JOINTS = [
    ('joint1', (0.0, 0.0, 0.0143), (0.0, 0.0, 0.0), (0.0, 0.0, -1.0), (-6.283185307, 6.283185307)),
    ('joint2', (0.0, -0.00744571, 0.1192), (0.0, 0.0, 0.0), (0.0, -1.0, 0.0), (-1.7, 1.7)),
    ('joint3', (0.0, -0.00475, 0.425), (0.0, 0.0, 0.0), (0.0, -1.0, 0.0), (-2.9, 0.7)),
    ('joint4', (-0.071, -0.01667929, 0.3138), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), (-6.283185307, 6.283185307)),
    ('joint5', (0.0, -0.0942, 0.11475), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0), (-2.1, 2.0)),
    ('joint6', (0.0, 0.0942, -0.01285), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), (-6.283185307, 6.283185307)),
]

# 固件联合限位：joint2 + joint3 必须落在这个区间。
JOINT_SUM_LIMITS = {
    (1, 2): (-4.6, -1.5707963267948966),  # joint2 + joint3
}


def joints_within_limits(q):
    """检查单轴限位和 joint2+joint3 联合限位。q 顺序同 ARM_JOINTS。"""
    for i, (_, _, _, _, (lo, hi)) in enumerate(ARM_JOINTS):
        if q[i] < lo - 1e-9 or q[i] > hi + 1e-9:
            return False
    for (a, b), (lo, hi) in JOINT_SUM_LIMITS.items():
        s = q[a] + q[b]
        if s < lo - 1e-9 or s > hi + 1e-9:
            return False
    return True

ARM_JOINT_NAMES = [j[0] for j in ARM_JOINTS]
GRIPPER_JOINT_NAMES = ['gripper_joint1', 'gripper_joint2']

# gripper_joint1 的行程（urdf/gripper.urdf.xacro 的 <limit>）。
# gripper_joint2 在 Gazebo 里不是 mimic，必须每帧都给相反数。
GRIPPER_LIMITS = (-1.163, 0.110)

# TCP（两指中点）到 gripper_plate 坐标系原点的距离。
# gripper_base_link 现在安装在 plate 顶面（mount z = gripper_lift + 0.0599
# = 0.0944 m），所以原 0.105 加上这段安装高度。
TCP_OFFSET = 0.1994

# 工具坐标系里夹爪闭合轴（由夹爪几何量得，未归一化）
CLOSE_TOOL = (0.506, 0.863, 0.0)

# 新版机械臂的零位（6 个关节全 0），作为 IK 的备用种子
NOMINAL_SEED = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]


def rpy_to_matrix(r, p, y):
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    rx = [[1, 0, 0], [0, cr, -sr], [0, sr, cr]]
    ry = [[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]]
    rz = [[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]
    return [[sum(rz[i][k] * sum(ry[k][j] * rx[j][l] for j in range(3))
                 for k in range(3)) for l in range(3)] for i in range(3)]


def build_chain(tcp_offset=TCP_OFFSET):
    """按 URDF 语义构建 KDL 链，末端再加一段 TCP（指尖中点）。

    对每个关节：
      child = parent * T(origin) * R(rpy) * R(axis, q)
    KDL Segment 的位姿是 T(o) * R(axis_world, q) * T(-o) * f_tip，
    所以取 o = origin、axis_world = R(rpy)*axis、
    f_tip = Frame(R(rpy), origin)。
    """
    chain = kdl.Chain()
    for name, xyz, rpy, axis, _ in ARM_JOINTS:
        rot = rpy_to_matrix(*rpy)
        axis_world = mat_vec(rot, axis)
        kdl_rot = kdl.Rotation(*[rot[i][j] for i in range(3) for j in range(3)])
        joint = kdl.Joint(
            name, kdl.Vector(*xyz), kdl.Vector(*axis_world), kdl.Joint.RotAxis)
        chain.addSegment(kdl.Segment(joint, kdl.Frame(kdl_rot, kdl.Vector(*xyz))))
    chain.addSegment(kdl.Segment(
        kdl.Joint('tcp', kdl.Joint.Fixed), kdl.Frame(kdl.Vector(0, 0, tcp_offset))))
    return chain


def tool_rotation(azimuth):
    """工具 z 轴水平指向 azimuth，闭合轴水平且垂直于 z 轴。

    与离线验证的 R_horiz 一致：
      a = (cos, sin, 0)         工具 z 轴（插入方向）
      c = a × z                 水平闭合方向
      e = a × c = (0, 0, -1)
      phi = atan2(-0.863, 0.506)（把闭合轴转到 c 所需的 roll）
      x' = cos(phi)c + sin(phi)e，y' = -sin(phi)c + cos(phi)e
    这样 R·(0.506, 0.863, 0) = c，即夹爪沿水平方向闭合。
    """
    ca, sa = math.cos(azimuth), math.sin(azimuth)
    a = (ca, sa, 0.0)
    c = (sa, -ca, 0.0)                    # a × z
    e = (0.0, 0.0, -1.0)                  # a × c
    phi = math.atan2(-CLOSE_TOOL[1], CLOSE_TOOL[0])
    cp, sp = math.cos(phi), math.sin(phi)
    xp = [cp * c[i] + sp * e[i] for i in range(3)]
    yp = [-sp * c[i] + cp * e[i] for i in range(3)]
    # 列为 x', y', a
    return [[xp[i], yp[i], a[i]] for i in range(3)]


def tool_down_rotation(close_dir=(0.0, 1.0, 0.0)):
    """工具 z 轴竖直向下（世界 -z），闭合轴水平指向 close_dir。

    从上方往下套（插销、竖着的物体）用这个姿态。
    构造方法：工具 xy 平面里闭合轴方向是 v = (0.506, 0.863)，
    夹角 phi = atan2(0.863, 0.506)。取平面内正交基
      u1 = d（期望的闭合方向）
      u2 = z' × u1
    令 x' = cos(phi) u1 - sin(phi) u2、y' = sin(phi) u1 + cos(phi) u2，
    就有 R·v̂ = cos(phi) x' + sin(phi) y' = u1 = d。
    """
    z = (0.0, 0.0, -1.0)
    d = _normalize((close_dir[0], close_dir[1], 0.0))
    if d is None:
        d = (0.0, 1.0, 0.0)
    u2 = _cross(z, d)
    phi = math.atan2(CLOSE_TOOL[1], CLOSE_TOOL[0])
    cp, sp = math.cos(phi), math.sin(phi)
    xp = [cp * d[i] - sp * u2[i] for i in range(3)]
    yp = [sp * d[i] + cp * u2[i] for i in range(3)]
    return [[xp[i], yp[i], z[i]] for i in range(3)]


def tool_rotation_align(axis_tool, mouth_dir, azimuth):
    """构造手腕姿态：把工具系里的 axis_tool 方向对准世界 mouth_dir，
    同时让工具 z 轴尽量保持水平方位角 azimuth。

    axis_tool 是"物体口部方向在工具坐标系里的表达"（v = R_tool^T · m），
    由实测物体位姿反算。理想侧夹时 v 垂直于工具 z 轴，本函数退化成与
    tool_rotation(azimuth) 同解；夹持有几度偏差、或立柱倾斜时，它仍然
    能把杯口轴线摆到与立柱轴线重合 —— 这是倾斜插销能插进去的关键。

    做法：工具系里取 s1 = v，s2 = 工具 z 在垂直于 s1 平面上的投影，
    s3 = s1 × s2；世界系里取 t1 = mouth_dir，t2 = 期望方位在垂直于 t1
    平面上的投影，t3 = t1 × t2。R = [t1 t2 t3]·[s1 s2 s3]^T，于是
    R 把 s1 精确映到 t1，并让工具 z 尽量靠近期望方位。
    """
    s1 = _normalize(axis_tool)
    t1 = _normalize(mouth_dir)
    if s1 is None or t1 is None:
        return None
    ez = (0.0, 0.0, 1.0)
    s2 = _normalize([ez[i] - sum(ez[j] * s1[j] for j in range(3)) * s1[i]
                     for i in range(3)])
    if s2 is None:                    # 口部方向与工具 z 轴重合，构造不唯一
        return None
    s3 = _cross(s1, s2)

    a = (math.cos(azimuth), math.sin(azimuth), 0.0)
    a_dot_t1 = sum(a[i] * t1[i] for i in range(3))
    t2 = _normalize([a[i] - a_dot_t1 * t1[i] for i in range(3)])
    if t2 is None:                    # 期望方位与立柱轴线平行，换一个水平方向
        t2 = _normalize(_cross(t1, (0.0, 0.0, 1.0)))
        if t2 is None:
            t2 = _normalize(_cross(t1, (1.0, 0.0, 0.0)))
        if t2 is None:
            return None
    t3 = _cross(t1, t2)

    S = [[s1[i], s2[i], s3[i]] for i in range(3)]   # 列为 s1 s2 s3
    T = [[t1[i], t2[i], t3[i]] for i in range(3)]   # 列为 t1 t2 t3
    return mat_mul(T, mat_t(S))


def _normalize(v):
    n = math.sqrt(sum(c * c for c in v))
    if n < 1e-9:
        return None
    return [c / n for c in v]


def _cross(a, b):
    return [a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0]]


def mat_vec(A, v):
    """3x3 矩阵乘三维向量。"""
    return [sum(A[i][j] * v[j] for j in range(3)) for i in range(3)]


def quat_to_mat(q):
    """四元数 (x, y, z, w) -> 3x3 旋转矩阵（行优先嵌套列表）。"""
    x, y, z, w = q
    n = math.sqrt(x * x + y * y + z * z + w * w) or 1.0
    x, y, z, w = x / n, y / n, z / n, w / n
    return [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]


def mat_mul(A, B):
    return [[sum(A[i][k] * B[k][j] for k in range(3)) for j in range(3)]
            for i in range(3)]


def mat_t(A):
    return [[A[j][i] for j in range(3)] for i in range(3)]


def mat_to_kdl(M):
    """3x3 旋转矩阵（行优先嵌套列表）-> PyKDL.Rotation。"""
    return kdl.Rotation(*[M[i][j] for i in range(3) for j in range(3)])


def kdl_to_mat(rotation):
    """PyKDL.Rotation -> 3x3 旋转矩阵（行优先嵌套列表）。"""
    return [[rotation[i, j] for j in range(3)] for i in range(3)]


def mat_axis_angle(A):
    """3x3 旋转矩阵 -> (单位轴, 转角 rad)。"""
    t = max(-1.0, min(1.0, (A[0][0] + A[1][1] + A[2][2] - 1.0) / 2.0))
    ang = math.acos(t)
    if ang < 1e-9:
        return [1.0, 0.0, 0.0], 0.0
    if math.sin(ang) < 1e-6:          # 接近 180°，取数值稳定的轴
        d = [max(0.0, (A[i][i] + 1.0) / 2.0) for i in range(3)]
        i = d.index(max(d))
        axis = [0.0, 0.0, 0.0]
        axis[i] = 1.0
        return axis, ang
    k = 1.0 / (2.0 * math.sin(ang))
    return [k * (A[2][1] - A[1][2]), k * (A[0][2] - A[2][0]),
            k * (A[1][0] - A[0][1])], ang


def axis_angle_mat(axis, ang):
    """单位轴 + 转角 -> 3x3 旋转矩阵（Rodrigues）。"""
    x, y, z = axis
    c, s = math.cos(ang), math.sin(ang)
    C = 1.0 - c
    return [
        [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
        [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
        [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
    ]
