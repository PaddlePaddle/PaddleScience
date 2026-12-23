# gPINN (poisson_1d)

=== "Model Training Command"

    ``` sh
    python poisson_1d.py
    ```

=== "Model Evaluation Command"

    ``` sh
    python poisson_1d.py mode=eval EVAL.pretrained_model_path=https://paddle-org.bj.bcebos.com/paddlescience/models/gpinn/gpinn_poisson_1d_pretrained.pdparams
    ```

=== "Model Export Command"

    ``` sh
    python poisson_1d.py mode=export device=cpu
    ```

=== "Model Inference Command"

    ``` sh
    python poisson_1d.py mode=infer INFER.device=cpu
    ```

Export and inference use the pretrained model below by default, so no retraining is required. The export prefix is `./inference/gpinn_poisson_1d`. PIR export produces `.json` and `.pdiparams` files, while the legacy format produces `.pdmodel` and `.pdiparams` files.

Inference accepts 1000 `float32` coordinates `x` in $[0,\pi]$ with shape `[1000, 1]` and returns the physical solution `u` with the same shape, rather than the raw MLP output. It saves a comparison plot `pred_u.png` and `infer_u.npz` containing `x` and `u` under `cfg.output_dir`. Static inference currently does not include `du/dx`.

| Pretrained Model | Metrics |
|:--| :--|
| [gpinn_poisson_1d_pretrained.pdparams](https://paddle-org.bj.bcebos.com/paddlescience/models/gpinn/gpinn_poisson_1d_pretrained.pdparams) | L2Rel/loss: 0.00006<br>L2Rel/L2Rel(u).u: 0.00335 |

## 1. Background Introduction

A PINN approximates the solution of a PDE with a neural network, and its loss consists of the equation residual plus the initial and boundary conditions. Because neural networks fit high-frequency components easily, a residual-only constraint tends to converge slowly in regions where the solution changes abruptly.

gPINN (gradient-enhanced PINN) adds gradient terms of the residual to the PINN loss: differentiating both sides of the equation with respect to the input coordinates yields higher-order equations that must hold as well. This constrains the derivatives of the residual directly during training, giving the network denser supervision and thus better accuracy. See [Gradient-enhanced physics-informed neural networks for forward and inverse PDE problems](https://doi.org/10.1016/j.cma.2022.114823).

## 2. Problem Definition

This case solves the 1D Poisson equation:

$$
-u''(x) = f(x), x \in [0, \pi]
$$

where the source term is

$$
f(x) = 8\sin(8x) + \sum_{i=1}^{4} i\sin(ix)
$$

The boundary conditions are non-homogeneous Dirichlet conditions:

$$
u(0) = 0, \qquad u(\pi) = \pi
$$

The analytical solution of this equation is

$$
u(x) = x + \frac{1}{8}\sin(8x) + \sum_{i=1}^{4} \frac{1}{i}\sin(ix)
$$

gPINN constrains the first derivative of the residual in addition to the residual itself, so the first derivative of $f$ is required as well:

$$
f'(x) = \cos(x) + 4\cos(2x) + 9\cos(3x) + 16\cos(4x) + 64\cos(8x)
$$

## 3. Problem Solving

Next, we will explain how to convert the problem into PaddleScience code step by step and solve the problem using deep learning methods.
In order to quickly understand PaddleScience, only key steps such as model construction, equation construction, and computational domain construction are described below, while other details please refer to [API Documentation](../api/arch.md).

### 3.1 Model Construction

In the gPINN problem, every known coordinate $x$ has a corresponding unknown $u$ to solve for. Here we use a simple MLP (Multilayer Perceptron) to represent the mapping $f: \mathbb{R}^1 \to \mathbb{R}^1$ from $x$ to $u$, i.e.:

$$
u = f(x)
$$

where $f$ is the MLP model itself, written in PaddleScience as

``` py linenums="78"
--8<--
examples/gpinn/poisson_1d.py:78:79
--8<--
```

The parameters used to initialize the model are configured in the configuration file:

``` yaml linenums="37"
--8<--
examples/gpinn/conf/poisson_1d.yaml:37:43
--8<--
```

By specifying the number of layers and neurons, we instantiate a neural network model `model` with 3 hidden layers of 20 neurons each.

### 3.2 Trial Solution Construction

To make the solution satisfy the homogeneous boundary conditions automatically, the network output is not used directly as $u$; instead a trial solution is constructed:

$$
u(x) = x + \tanh(x)\tanh(\pi - x)N(x)
$$

where $N$ is the network output. Since $\tanh(0) = 0$ and $\tanh(\pi - \pi) = 0$, the trial solution vanishes at $x = 0$ and $x = \pi$ for any $N$, so no extra constraint is needed for the boundary conditions.

The trial solution is written as a sympy expression, so that the equation can differentiate it and the validator and the plots can evaluate it:

``` py linenums="64"
--8<--
examples/gpinn/poisson_1d.py:64:74
--8<--
```

### 3.3 Equation Construction

Both gPINN residuals require derivatives of the trial solution, so the custom equation class `gPINN1D` takes a `trial_solution` argument, differentiates it to second and third order, and subtracts the source term and its derivative:

``` py linenums="29"
--8<--
examples/gpinn/poisson_1d.py:29:62
--8<--
```

`res1` is the residual of the original equation and `res2` is its derivative with respect to $x$. The equation differentiates the whole trial solution rather than the network output, so the network output is differentiated at most to third order and [jet forward-mode differentiation](../user_guide.md#29-jet-forward-mode-differentiation) can be enabled with `use_jet=True` to speed it up.

### 3.4 Computational Domain Construction

This case lives on the 1D region $(0, \pi)$, so the built-in spatial geometry `Interval` can be used directly as the computational domain.

``` py linenums="90"
--8<--
examples/gpinn/poisson_1d.py:90:91
--8<--
```

### 3.5 Constraint Construction

Since the trial solution already satisfies the boundary conditions, only one equation constraint acting on the interior points is needed.

Before defining the constraint, the number of sampling points has to be specified, i.e. how many points are sampled in the corresponding computational domain, together with the general sampling configuration.

``` yaml linenums="32"
--8<--
examples/gpinn/conf/poisson_1d.yaml:32:35
--8<--
```

Taking the `InteriorConstraint` acting on interior points as an example:

``` py linenums="99"
--8<--
examples/gpinn/poisson_1d.py:99:107
--8<--
```

`res2` is the derivative term of the residual and is usually one order of magnitude larger than `res1`, so a weight of 0.01 is given to `res2` in the loss to keep the gradient term from dominating training.

### 3.6 Hyperparameter Setting

Next we need to specify the number of training epochs in the configuration file. Based on experience, 20000 epochs are used here, with an evaluation interval of 1000 epochs.

``` yaml linenums="45"
--8<--
examples/gpinn/conf/poisson_1d.yaml:45:52
--8<--
```

### 3.7 Optimizer Construction

The optimizer is called during training to update the model parameters. Here the commonly used `Adam` optimizer is chosen with a learning rate of 0.001.

``` py linenums="114"
--8<--
examples/gpinn/poisson_1d.py:114:115
--8<--
```

### 3.8 Validator Construction

During training the model is usually evaluated on the validation (test) set at a fixed epoch interval, so `ppsci.validate.GeometryValidator` is used to build the validator.

``` py linenums="117"
--8<--
examples/gpinn/poisson_1d.py:117:139
--8<--
```

`output_expr` takes the sympy expression of the trial solution directly, and `Solver` converts it with `ppsci.lambdify` automatically, so what gets evaluated is $u$ itself rather than the network output.

### 3.9 Model Training, Evaluation and Visualization

After the setup above, simply pass the instantiated objects to `ppsci.solver.Solver` in order and start training and evaluation.

``` py linenums="142"
--8<--
examples/gpinn/poisson_1d.py:142:155
--8<--
```

Once training finishes, the predicted curves of $u$ and $\frac{du}{dx}$ are plotted and compared with the analytical solution:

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

`Solver.predict` does not convert sympy expressions for the caller, so `expr_dict` receives the trial solution already converted by `ppsci.lambdify`.

## 4. Complete Code

``` py linenums="1" title="poisson_1d.py"
--8<--
examples/gpinn/poisson_1d.py
--8<--
```

## 5. Result Display

The trained model is used to predict on 1000 points uniformly sampled from the computational domain. The results are shown below, with $x$ on the horizontal axis and the corresponding prediction on the vertical axis.

Evaluating the pretrained model gives a relative L2 error of 0.00335 for $u$ (`L2Rel/L2Rel(u).u`) with an evaluation loss of 0.00006 (`L2Rel/loss`), which is basically consistent with the analytical solution. The pretrained weights come from the default eager-mode run, i.e. without graph compilation and jet forward-mode differentiation.

<figure markdown>
  ![gpinn_u](https://paddle-org.bj.bcebos.com/paddlescience/docs/gpinn/pred_u.png){ loading=lazy }
  <figcaption>Model prediction u</figcaption>
</figure>

<figure markdown>
  ![gpinn_dudx](https://paddle-org.bj.bcebos.com/paddlescience/docs/gpinn/pred_dudx.png){ loading=lazy }
  <figcaption>Model prediction du/dx</figcaption>
</figure>

## 6. References

- [Gradient-enhanced physics-informed neural networks for forward and inverse PDE problems](https://doi.org/10.1016/j.cma.2022.114823)
- [gPINN](https://github.com/lu-group/gpinn)
