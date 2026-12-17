# PyMOL 结构对照 · 官方面板

公开版包含六对预测 SDF。原始口袋与参考配体请从自有数据补齐，详见 [本地恢复说明](cases/README.md)。缺少原始文件时，脚本只显示两份预测。

每例均取同一复合物、种子、冻结权重和起始姿态。按预定义机制从成功转化中挑选，案例不用于成功率估计。蛋白为原始 pocket10 截取，所有配体均在原蛋白坐标系，未做事后叠合。红色为优化前，青色为优化后。进入各子目录后在 PyMOL 中执行 `@view.pml`。原始配体只供展示，未用于自检选优。

表中列出有坐标时原始自检失败项。全分母统计另将断连轨迹各项记为 0。观察原子对的距离与全分子最短非键距离分别列出，原子编号从 1 开始。PyMOL 请使用空白会话，脚本会重置当前对象。

## 1　倒伞　ID 37　N = 6　种子 46703

父体 2626，严格双未见否。[优化前](cases/01_id37_s46703/before.sdf) · [优化后](cases/01_id37_s46703/after.sdf) · [PyMOL](cases/01_id37_s46703/view.pml)

原始口袋 `ROCO4_DICDI_1009_1292_0/4f1m_A_rec_4f1m_acp_lig_tt_min_0_pocket10.pdb`  
原始配体 `ROCO4_DICDI_1009_1292_0/4f1m_A_rec_4f1m_acp_lig_tt_min_0.sdf`

历史模板 `27/O[C@@H]1COC[C@@H]1O` 的 donor 1341、映射 0 命中筛除规则，最小角度从 110.9° 映射到 61.2°。tip 至邻居为 1.495 Å。改用 M2 后通过。两组最终选边一致。 观察原子 18、14，距离 1.411 → 2.347 Å。

|方案|未通过项|非键最短 Å|非键对|蛋白最短 Å|蛋白对|方向错误|目标超差|physical|success|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
|OLD18_TREE_OPEN|ok_nonbond|1.411|1|2.464|0|0|0|0|0|
|M2_OPEN_BASE|完整通过|1.877|0|2.365|0|0|0|1|1|

## 2　倒伞　ID 17　N = 4　种子 46703

父体 505，严格双未见否。[优化前](cases/02_id17_s46703/before.sdf) · [优化后](cases/02_id17_s46703/after.sdf) · [PyMOL](cases/02_id17_s46703/view.pml)

原始口袋 `MENE_BACSU_2_486_0/5bur_A_rec_5x8f_amp_lig_tt_docked_7_pocket10.pdb`  
原始配体 `MENE_BACSU_2_486_0/5bur_A_rec_5x8f_amp_lig_tt_docked_7.sdf`

历史模板 `13/O=[PH](O)O` 的 donor 1008、映射 0 命中筛除规则，最小角度从 97.7° 映射到 59.1°。tip 至邻居为 1.569 Å。改用 M2 后通过。两组最终选边一致。 观察原子 19、20，距离 1.574 → 2.345 Å。

|方案|未通过项|非键最短 Å|非键对|蛋白最短 Å|蛋白对|方向错误|目标超差|physical|success|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
|OLD18_TREE_OPEN|ok_nonbond|1.574|1|2.621|0|0|0|0|0|
|M2_OPEN_BASE|完整通过|2.124|0|2.753|0|0|0|1|1|

## 3　W1　ID 19　N = 8　种子 28109

父体 100041，严格双未见否。[优化前](cases/03_id19_s28109/before.sdf) · [优化后](cases/03_id19_s28109/after.sdf) · [PyMOL](cases/03_id19_s28109/view.pml)

原始口袋 `NEP_HUMAN_54_750_0/1r1h_A_rec_1r1h_bir_lig_tt_docked_1_pocket10.pdb`  
原始配体 `NEP_HUMAN_54_750_0/1r1h_A_rec_1r1h_bir_lig_tt_docked_1.sdf`

同一 M2 首遍起点、同一组固定原子端点。零排斥时存在 hop 7 的非键碰撞，加入 W1 后消失，前后蛋白碰撞均为零。 观察原子 8、14，距离 1.434 → 2.345 Å。

|方案|未通过项|非键最短 Å|非键对|蛋白最短 Å|蛋白对|方向错误|目标超差|physical|success|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
|M2_OPEN_ZERO_UNCOND|ok_nonbond|1.434|2|2.029|0|0|0|0|0|
|M2_OPEN_W1_UNCOND|完整通过|1.690|0|1.874|0|0|0|1|1|

## 4　W1　ID 76　N = 7　种子 46703

父体 2383，严格双未见否。[优化前](cases/04_id76_s46703/before.sdf) · [优化后](cases/04_id76_s46703/after.sdf) · [PyMOL](cases/04_id76_s46703/view.pml)

原始口袋 `ABL2_HUMAN_274_551_0/4xli_B_rec_4xli_1n1_lig_tt_min_0_pocket10.pdb`  
原始配体 `ABL2_HUMAN_274_551_0/4xli_B_rec_4xli_1n1_lig_tt_min_0.sdf`

同一 M2 首遍起点、同一组固定原子端点。零排斥时存在 hop 5 的非键碰撞，加入 W1 后消失，前后蛋白碰撞均为零。 观察原子 4、10，距离 1.071 → 2.034 Å。

|方案|未通过项|非键最短 Å|非键对|蛋白最短 Å|蛋白对|方向错误|目标超差|physical|success|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
|M2_OPEN_ZERO_UNCOND|ok_nonbond、ok_overlap|1.071|1|2.258|0|0|0|0|0|
|M2_OPEN_W1_UNCOND|完整通过|1.967|0|2.241|0|0|0|1|1|

## 5　双未见　ID 22　N = 8　种子 46703

父体 100020，严格双未见是。[优化前](cases/05_id22_s46703/before.sdf) · [优化后](cases/05_id22_s46703/after.sdf) · [PyMOL](cases/05_id22_s46703/view.pml)

原始口袋 `NR1H4_HUMAN_258_486_0/5q0k_A_rec_5q0q_9ld_lig_tt_docked_0_pocket10.pdb`  
原始配体 `NR1H4_HUMAN_258_486_0/5q0k_A_rec_5q0q_9ld_lig_tt_docked_0.sdf`

同一严格双未见复合物的全配方对照，涉及解码、模板和精修多项变化。 观察原子 2、22，距离 1.432 → 10.561 Å。

|方案|未通过项|非键最短 Å|非键对|蛋白最短 Å|蛋白对|方向错误|目标超差|physical|success|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
|OLD18_ORIG|ok_nonbond、ok_direction|1.432|1|2.462|0|1|0|0|0|
|M2_OPEN_W1_TRIG|完整通过|2.138|0|1.759|0|0|0|1|1|

## 6　双未见　ID 1　N = 8　种子 46703

父体 100033，严格双未见是。[优化前](cases/06_id1_s46703/before.sdf) · [优化后](cases/06_id1_s46703/after.sdf) · [PyMOL](cases/06_id1_s46703/view.pml)

原始口袋 `GLMU_STRPN_2_459_0/4aaw_A_rec_4ac3_r83_lig_tt_min_0_pocket10.pdb`  
原始配体 `GLMU_STRPN_2_459_0/4aaw_A_rec_4ac3_r83_lig_tt_min_0.sdf`

同一严格双未见复合物的全配方对照，涉及解码、模板和精修多项变化。 观察原子 4、30，距离 0.672 → 5.213 Å。

|方案|未通过项|非键最短 Å|非键对|蛋白最短 Å|蛋白对|方向错误|目标超差|physical|success|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
|OLD18_ORIG|connected、ok_nonbond、ok_overlap、ok_target、ok_direction|0.672|7|2.817|0|2|1|0|0|
|M2_OPEN_W1_TRIG|完整通过|2.266|0|2.540|0|0|0|1|1|
