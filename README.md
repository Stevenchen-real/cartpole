一个手搓的RL仓库，但目前专职用来在cartpole这个任务上训练

模型采用transformer，对于cartpole来说是大炮打蚊子了，主要是为了后续扩展做小规模测试

很喜欢用cycle.py看着这个小木棍在屏幕上晃来晃去，宝宝你是一根小木棍？

后续希望解决一下策略输出头只能取离散值的问题，等我再研究研究

update 2026/7/15 :

- 更新了 Arcobot 和 MountainCar 的训练

- 新增了环境配置文件

- 统一了act和reward的修饰

- 新增了效果很差的Gaussian Noise版本

update 2026/7/16 :

- 更新了 Pendulum 的训练

- Gaussian Noise 站起来了