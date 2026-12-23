# gPINN(poisson_1d)

=== "模型训练命令"

    ``` sh
    python poisson_1d.py
    ```

=== "模型评估命令"

    ``` sh
    python poisson_1d.py mode=eval EVAL.pretrained_model_path=https://paddle-org.bj.bcebos.com/paddlescience/models/gpinn/gpinn_poisson_1d_pretrained.pdparams
    ```

=== "模型导出命令"

    ``` sh
    python poisson_1d.py mode=export device=cpu
    ```

=== "模型推理命令"

    ``` sh
    python poisson_1d.py mode=infer INFER.device=cpu
    ```

导出和推理默认使用下方预训练模型，无需重新训练。导出文件前缀为 `./inference/gpinn_poisson_1d`；PIR 格式生成 `.json` 和 `.pdiparams`，旧格式生成 `.pdmodel` 和 `.pdiparams`。

推理输入为 $[0,\pi]$ 内 1000 个 `float32` 坐标 `x`（形状 `[1000, 1]`），输出为同形状的物理解 `u`，而非原始 MLP 网络项。`cfg.output_dir` 中会保存预测对比图 `pred_u.png` 和包含 `x`、`u` 的 `infer_u.npz`。当前静态推理不包含 `du/dx`。

| 预训练模型  | 指标 |
|:--| :--|
| [gpinn_poisson_1d_pretrained.pdparams](https://paddle-org.bj.bcebos.com/paddlescience/models/gpinn/gpinn_poisson_1d_pretrained.pdparams) | L2Rel/loss: 0.00006<br>L2Rel/L2Rel(u).u: 0.00335 |

## 1. 背景简介

PINN 用神经网络拟合偏微分方程的解，损失函数由方程残差和初边值条件两部分组成。由于神经网络本身容易拟合高频成分，仅用残差约束时，解在梯度变化剧烈的区域往往收敛较慢。

gPINN(gradient-enhanced PINN)在 PINN 的损失函数中额外加入残差的梯度项，把方程两边同时对输入坐标求导，得到的高阶方程同样要求成立。这样做相当于在训练中直接约束残差的各阶导数，为网络提供了更密集的监督信息，从而提升求解精度。相关工作见 [Gradient-enhanced physics-informed neural networks for forward and inverse PDE problems](https://doi.org/10.1016/j.cma.2022.114823)。

## 2. 问题定义

本案例求解一维 Poisson 方程：

$$
-u''(x) = f(x), x \in [0, \pi]
$$

其中源项为

$$
f(x) = 8\sin(8x) + \sum_{i=1}^{4} i\sin(ix)
$$

边界条件为非齐次狄利克雷边界条件：

$$
u(0) = 0, \qquad u(\pi) = \pi
$$

该方程的解析解为

$$
u(x) = x + \frac{1}{8}\sin(8x) + \sum_{i=1}^{4} \frac{1}{i}\sin(ix)
$$

gPINN 在残差之外再加入残差的一阶导数约束，因此还需要 $f$ 的一阶导数：

$$
f'(x) = \cos(x) + 4\cos(2x) + 9\cos(3x) + 16\cos(4x) + 64\cos(8x)
$$

## 3. 问题求解

接下来开始讲解如何将问题一步一步地转化为 PaddleScience 代码，用深度学习的方法求解该问题。
为了快速理解 PaddleScience，接下来仅对模型构建、方程构建、计算域构建等关键步骤进行阐述，而其余细节请参考 [API文档](../api/arch.md)。

### 3.1 模型构建

在 gPINN 问题中，每一个已知的坐标点 $x$ 都有对应的待求解的未知量 $u$，我们在这里使用比较简单的 MLP(Multilayer Perceptron, 多层感知机) 来表示 $x$ 到 $u$ 的映射函数 $f: \mathbb{R}^1 \to \mathbb{R}^1$，即：

$$
u = f(x)
$$

上式中 $f$ 即为 MLP 模型本身，用 PaddleScience 代码表示如下

``` py linenums="78"
--8<--
examples/gpinn/poisson_1d.py:78:79
--8<--
```

其中，用于初始化模型的参数通过配置文件进行配置：

``` yaml linenums="37"
--8<--
examples/gpinn/conf/poisson_1d.yaml:37:43
--8<--
```

接着通过指定 MLP 的层数、神经元个数，我们就实例化出了一个拥有 3 层隐藏层，每层神经元数为 20 的神经网络模型 `model`。

### 3.2 试探解构建

为了让解自动满足齐次边界条件，此处不直接用网络的输出作为 $u$，而是构造试探解(trial solution)：

$$
u(x) = x + \tanh(x)\tanh(\pi - x)N(x)
$$

其中 $N$ 为网络输出。由于 $\tanh(0) = 0$、$\tanh(\pi - \pi) = 0$，无论 $N$ 取何值，试探解在 $x = 0$ 和 $x = \pi$ 处都为零，因此边界条件不需要再额外构建约束。

试探解写成 sympy 表达式，交给方程求导，同时也用于验证和绘图：

``` py linenums="64"
--8<--
examples/gpinn/poisson_1d.py:64:74
--8<--
```

### 3.3 方程构建

gPINN 的两个残差需要对试探解求导，因此自定义方程类 `gPINN1D` 接收 `trial_solution` 参数，对其求二阶、三阶导数后与源项及其导数相减：

``` py linenums="29"
--8<--
examples/gpinn/poisson_1d.py:29:62
--8<--
```

`res1` 是原方程的残差，`res2` 是其对 $x$ 求导后的残差。方程对整个试探解求导，而不是对网络输出求导，这样网络输出的导数最高为三阶，可以通过 `use_jet=True` 开启 [jet 前向微分](../user_guide.md#24-jet) 来加速。

### 3.4 计算域构建

本案例作用在 $(0, \pi)$ 的一维区域上，因此可以直接使用 PaddleScience 内置的空间几何 `Interval` 作为计算域。

``` py linenums="90"
--8<--
examples/gpinn/poisson_1d.py:90:91
--8<--
```

### 3.5 约束构建

由于试探解已经满足边界条件，本案例只需要一个作用在内部点上的方程约束。

在定义约束之前，需要给约束指定采样点个数，表示在其对应计算域内采样数据的数量，以及通用的采样配置。

``` yaml linenums="32"
--8<--
examples/gpinn/conf/poisson_1d.yaml:32:35
--8<--
```

以作用在内部点上的 `InteriorConstraint` 为例，代码如下：

``` py linenums="99"
--8<--
examples/gpinn/poisson_1d.py:99:107
--8<--
```

`res2` 是残差的导数项，其数值通常比 `res1` 大一个量级，因此损失函数中给 `res2` 设置了 0.01 的权重，避免梯度项主导训练。

### 3.6 超参数设定

接下来我们需要在配置文件中指定训练轮数，此处按实验经验，使用两万轮训练轮数，评估间隔为一千轮。

``` yaml linenums="45"
--8<--
examples/gpinn/conf/poisson_1d.yaml:45:52
--8<--
```

### 3.7 优化器构建

训练过程会调用优化器来更新模型参数，此处选择较为常用的 `Adam` 优化器，学习率为 0.001。

``` py linenums="114"
--8<--
examples/gpinn/poisson_1d.py:114:115
--8<--
```

### 3.8 评估器构建

在训练过程中通常会按一定轮数间隔，用验证集（测试集）评估当前模型的训练情况，因此使用 `ppsci.validate.GeometryValidator` 构建评估器。

``` py linenums="117"
--8<--
examples/gpinn/poisson_1d.py:117:139
--8<--
```

`output_expr` 直接传入试探解的 sympy 表达式，`Solver` 会自动调用 `ppsci.lambdify` 转换，因此评估的就是 $u$ 本身而不是网络输出。

### 3.9 模型训练、评估与可视化

完成上述设置之后，只需要将上述实例化的对象按顺序传递给 `ppsci.solver.Solver`，然后启动训练、评估。

``` py linenums="142"
--8<--
examples/gpinn/poisson_1d.py:142:155
--8<--
```

训练结束后分别绘制 $u$ 和 $\frac{du}{dx}$ 的预测曲线，与解析解对比：

``` py linenums="156"
--8<--
examples/gpinn/poisson_1d.py:156:179
--8<--
```

``` py linenums="181"
--8<--
examples/gpinn/poisson_1d.py:181:219
--8<--
```

`Solver.predict` 不会替调用方转换 sympy 表达式，因此 `expr_dict` 中传入的是 `ppsci.lambdify` 转换后的试探解。

## 4. 完整代码

``` py linenums="1" title="poisson_1d.py"
--8<--
examples/gpinn/poisson_1d.py
--8<--
```

## 5. 结果展示

使用训练得到的模型对计算域中均匀取的 1000 个点进行预测，预测结果如下所示。图像中横坐标为 $x$，纵坐标为对应的预测结果 $u$。

使用预训练模型评估，$u$ 的相对 L2 误差为 0.00335（`L2Rel/L2Rel(u).u`），评估损失为 0.00006（`L2Rel/loss`），与解析解基本一致。该预训练模型由默认的动态图训练得到，即未开启编译加速与 jet 前向微分。

<figure markdown>
  ![gpinn_u](https://paddle-org.bj.bcebos.com/paddlescience/docs/gpinn/pred_u.png){ loading=lazy }
  <figcaption>模型预测结果 u</figcaption>
</figure>

<figure markdown>
  ![gpinn_dudx](https://paddle-org.bj.bcebos.com/paddlescience/docs/gpinn/pred_dudx.png){ loading=lazy }
  <figcaption>模型预测结果 du/dx</figcaption>
</figure>

## 6. 参考资料

- [Gradient-enhanced physics-informed neural networks for forward and inverse PDE problems](https://doi.org/10.1016/j.cma.2022.114823)
- [gPINN](https://github.com/lu-group/gpinn)
