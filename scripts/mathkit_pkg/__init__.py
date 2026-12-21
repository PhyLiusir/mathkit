# -*- coding: utf-8 -*-
"""mathkit 内部模块化实现包。

模块分层（无循环依赖）：
  _state.py   : RuntimeState、表达式安全守卫、parse/Out/se/计时
  hardened.py : 原 math_tool 加固层（_MT_Out、cmd_*、_mt_main、_delegate）
  domains.py  : 代数/靶向化简/微积分/围道/求解/线代/数论/统计/逻辑/代码生成/几何/置换/绘图
  physics.py  : 单位/Wigner/CG/氢原子/Dirac/物理符号保护/矢量/相量/量纲/变分/规范场
  gr_core.py  : GR 基础张量/协变导数/Lie/Bianchi/Killing
  gr_ext.py   : ADM/能量条件/结构常数/Kerr 稀疏标量曲率/NP/微分形式/c_tensor 分发
"""
