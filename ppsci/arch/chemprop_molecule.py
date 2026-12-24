from __future__ import annotations

import math
from functools import reduce
from typing import Any
from typing import Dict
from typing import List
from typing import Optional
from typing import Sequence
from typing import Tuple
from typing import Union

import numpy as np
import paddle
from omegaconf import DictConfig

try:
    from rdkit import Chem
except ModuleNotFoundError:
    pass


from ppsci.arch.chemprop_molecule_utils import BatchMolGraph
from ppsci.arch.chemprop_molecule_utils import TrainArgs
from ppsci.arch.chemprop_molecule_utils import get_activation_function
from ppsci.arch.chemprop_molecule_utils import get_atom_fdim
from ppsci.arch.chemprop_molecule_utils import get_bond_fdim
from ppsci.arch.chemprop_molecule_utils import index_select_ND


class MPNEncoder(paddle.nn.Layer):
    """Message Passing Neural Network encoder for molecules.

    Encodes atom/bond features via iterative message passing.

    Args:
        args: Model arguments in a `TrainArgs` instance.
        atom_fdim: Atom feature vector dimension.
        bond_fdim: Bond feature vector dimension.
        hidden_size: Hidden layer dimension.
        bias: Whether to add bias to linear layers.
        depth: Number of message passing steps.
    """

    def __init__(
        self,
        args: TrainArgs,
        atom_fdim: int,
        bond_fdim: int,
        hidden_size: Optional[int] = None,
        bias: Optional[bool] = None,
        depth: Optional[int] = None,
    ):
        super(MPNEncoder, self).__init__()
        self.atom_fdim = atom_fdim
        self.bond_fdim = bond_fdim
        self.atom_messages = args.atom_messages
        self.hidden_size = hidden_size or args.hidden_size
        self.bias = bias or args.bias
        self.depth = depth or args.depth
        self.dropout = args.dropout
        self.layers_per_message = 1
        self.undirected = args.undirected
        self.device = args.device
        self.aggregation = args.aggregation
        self.aggregation_norm = args.aggregation_norm

        # Dropout
        self.dropout_layer = paddle.nn.Dropout(p=self.dropout)

        # Activation
        self.act_func = get_activation_function(args.activation)

        # Cached zeros
        self.cached_zero_vector = paddle.base.framework.EagerParamBase.from_tensor(
            tensor=paddle.zeros(shape=self.hidden_size), trainable=False
        )

        # Input
        input_dim = self.atom_fdim if self.atom_messages else self.bond_fdim
        self.W_i = paddle.nn.Linear(
            in_features=input_dim, out_features=self.hidden_size, bias_attr=self.bias
        )
        if self.atom_messages:
            w_h_input_size = self.hidden_size + self.bond_fdim
        else:
            w_h_input_size = self.hidden_size
        self.W_h = paddle.nn.Linear(
            in_features=w_h_input_size,
            out_features=self.hidden_size,
            bias_attr=self.bias,
        )
        self.W_o = paddle.nn.Linear(
            in_features=self.atom_fdim + self.hidden_size, out_features=self.hidden_size
        )
        if args.atom_descriptors == "descriptor":
            self.atom_descriptors_size = args.atom_descriptors_size
            self.atom_descriptors_layer = paddle.nn.Linear(
                in_features=self.hidden_size + self.atom_descriptors_size,
                out_features=self.hidden_size + self.atom_descriptors_size,
            )

    def forward(
        self, mol_graph, atom_descriptors_batch: Optional[List[np.ndarray]] = None
    ) -> paddle.Tensor:
        """Encode a batch of molecular graphs.

        Args:
            mol_graph: A `BatchMolGraph` representing a batch of molecular graphs.
            atom_descriptors_batch: Optional list of numpy arrays with additional atomic descriptors.

        Returns:
            `paddle.Tensor`: Shape `(num_molecules, hidden_size)` with the encoding of each molecule.

        Raises:
            ValueError: If descriptor count does not match the number of atoms.
        """
        if atom_descriptors_batch is not None:
            atom_descriptors_batch = [
                np.zeros([1, tuple(atom_descriptors_batch[0].shape)[1]])
            ] + atom_descriptors_batch
            atom_descriptors_batch = (
                paddle.to_tensor(data=np.concatenate(atom_descriptors_batch, axis=0))
                .astype(dtype="float32")
                .to(self.device)
            )

        if hasattr(mol_graph, "get_components"):
            (
                f_atoms,
                f_bonds,
                a2b,
                b2a,
                b2revb,
                a_scope,
                b_scope,
            ) = mol_graph.get_components(atom_messages=self.atom_messages)
            f_atoms, f_bonds, a2b, b2a, b2revb = (
                f_atoms.to(self.device),
                f_bonds.to(self.device),
                a2b.to(self.device),
                b2a.to(self.device),
                b2revb.to(self.device),
            )
            if self.atom_messages:
                a2a = mol_graph.get_a2a().to(self.device)
        else:
            f_atoms, f_bonds, a2b, b2a, b2revb, a_scope, b_scope = mol_graph
            f_atoms, f_bonds, a2b, b2a, b2revb = (
                f_atoms.to(self.device),
                f_bonds.to(self.device),
                a2b.to(self.device),
                b2a.to(self.device),
                b2revb.to(self.device),
            )
            if self.atom_messages:
                a2a = b2a[a2b].to(self.device)
        if self.atom_messages:
            input = self.W_i(f_atoms)
        else:
            input = self.W_i(f_bonds)
        message = self.act_func(input)

        for depth in range(self.depth - 1):
            if self.undirected:
                message = (message + message[b2revb]) / 2
            if self.atom_messages:
                nei_a_message = index_select_ND(message, a2a)
                nei_f_bonds = index_select_ND(f_bonds, a2b)
                nei_message = paddle.concat(x=(nei_a_message, nei_f_bonds), axis=2)
                message = nei_message.sum(axis=1)
            else:
                nei_a_message = index_select_ND(message, a2b)
                a_message = nei_a_message.sum(axis=1)
                rev_message = message[b2revb]
                message = a_message[b2a] - rev_message
            message = self.W_h(message)
            message = self.act_func(input + message)
            message = self.dropout_layer(message)
        a2x = a2a if self.atom_messages else a2b
        nei_a_message = index_select_ND(message, a2x)
        a_message = nei_a_message.sum(axis=1)
        a_input = paddle.concat(x=[f_atoms, a_message], axis=1)
        atom_hiddens = self.act_func(self.W_o(a_input))
        atom_hiddens = self.dropout_layer(atom_hiddens)
        if atom_descriptors_batch is not None:
            if len(atom_hiddens) != len(atom_descriptors_batch):
                raise ValueError(
                    "The number of atoms is different from the length of the extra atom features"
                )
            atom_hiddens = paddle.concat(
                x=[atom_hiddens, atom_descriptors_batch], axis=1
            )
            atom_hiddens = self.atom_descriptors_layer(atom_hiddens)
            atom_hiddens = self.dropout_layer(atom_hiddens)
        mol_vecs = []
        for i, (a_start, a_size) in enumerate(a_scope):
            if a_size == 0:
                mol_vecs.append(self.cached_zero_vector)
            else:
                start_0 = atom_hiddens.shape[0] + a_start if a_start < 0 else a_start
                cur_hiddens = paddle.slice(
                    atom_hiddens, [0], [start_0], [start_0 + a_size]
                )
                mol_vec = cur_hiddens
                if self.aggregation == "mean":
                    mol_vec = mol_vec.sum(axis=0) / a_size
                elif self.aggregation == "sum":
                    mol_vec = mol_vec.sum(axis=0)
                elif self.aggregation == "norm":
                    mol_vec = mol_vec.sum(axis=0) / self.aggregation_norm
                mol_vecs.append(mol_vec)
        mol_vecs = paddle.stack(x=mol_vecs, axis=0)
        return mol_vecs


class MPN(paddle.nn.Layer):
    """Wrapper around `MPNEncoder` which handles input featurization.

    Args:
        args: Model arguments in a `TrainArgs` instance.
        atom_fdim: Atom feature vector dimension.
        bond_fdim: Bond feature vector dimension.
    """

    def __init__(
        self,
        args: TrainArgs,
        atom_fdim: Optional[int] = None,
        bond_fdim: Optional[int] = None,
    ):
        super(MPN, self).__init__()
        self.reaction = args.reaction
        self.reaction_solvent = args.reaction_solvent
        self.atom_fdim = atom_fdim or get_atom_fdim(
            overwrite_default_atom=args.overwrite_default_atom_features,
            is_reaction=self.reaction or self.reaction_solvent,
        )
        self.bond_fdim = bond_fdim or get_bond_fdim(
            overwrite_default_atom=args.overwrite_default_atom_features,
            overwrite_default_bond=args.overwrite_default_bond_features,
            atom_messages=args.atom_messages,
            is_reaction=self.reaction or self.reaction_solvent,
        )
        self.features_only = args.features_only
        self.use_input_features = args.use_input_features
        self.device = args.device
        self.atom_descriptors = args.atom_descriptors
        self.overwrite_default_atom_features = args.overwrite_default_atom_features
        self.overwrite_default_bond_features = args.overwrite_default_bond_features
        if self.features_only:
            return
        if not self.reaction_solvent:
            if args.mpn_shared:
                self.encoder = paddle.nn.LayerList(
                    sublayers=[MPNEncoder(args, self.atom_fdim, self.bond_fdim)]
                    * args.number_of_molecules
                )
            else:
                self.encoder = paddle.nn.LayerList(
                    sublayers=[
                        MPNEncoder(args, self.atom_fdim, self.bond_fdim)
                        for _ in range(args.number_of_molecules)
                    ]
                )
        else:
            self.encoder = MPNEncoder(args, self.atom_fdim, self.bond_fdim)
            self.atom_fdim_solvent = get_atom_fdim(
                overwrite_default_atom=args.overwrite_default_atom_features,
                is_reaction=False,
            )
            self.bond_fdim_solvent = get_bond_fdim(
                overwrite_default_atom=args.overwrite_default_atom_features,
                overwrite_default_bond=args.overwrite_default_bond_features,
                atom_messages=args.atom_messages,
                is_reaction=False,
            )
            self.encoder_solvent = MPNEncoder(
                args,
                self.atom_fdim_solvent,
                self.bond_fdim_solvent,
                args.hidden_size_solvent,
                args.bias_solvent,
                args.depth_solvent,
            )

    def forward(
        self,
        batch: Union[
            List[List[str]],
            List[List[Chem.Mol]],
            List[List[Tuple[Chem.Mol, Chem.Mol]]],
            List[BatchMolGraph],
        ],
        features_batch: Optional[List[np.ndarray]] = None,
        atom_descriptors_batch: Optional[List[np.ndarray]] = None,
        atom_features_batch: Optional[List[np.ndarray]] = None,
        bond_features_batch: Optional[List[np.ndarray]] = None,
    ) -> paddle.Tensor:
        """Encode a batch of molecules.

        Args:
            batch: List of lists of SMILES or RDKit molecules, or a list of `BatchMolGraph`.
                Outer list length is `num_molecules`; inner list length is `number_of_molecules`.
            features_batch: Optional list of numpy arrays with additional features.
            atom_descriptors_batch: Optional list of numpy arrays with atom descriptors.
            atom_features_batch: Optional list of numpy arrays with atom features.
            bond_features_batch: Optional list of numpy arrays with bond features.

        Returns:
            `paddle.Tensor`: Shape `(num_molecules, hidden_size)` containing encodings per molecule.
        """
        """
        if type(batch[0]) != BatchMolGraph:
            batch = [[mols[i] for mols in batch] for i in range(len(batch[0]))]
            if self.atom_descriptors == 'feature':
                if len(batch) > 1:
                    raise NotImplementedError(
                        'Atom/bond descriptors are currently only supported with one molecule per input (i.e., number_of_molecules = 1).'
                        )
                batch = [mol2graph(mols=b, atom_features_batch=
                    atom_features_batch, bond_features_batch=
                    bond_features_batch, overwrite_default_atom_features=
                    self.overwrite_default_atom_features,
                    overwrite_default_bond_features=self.
                    overwrite_default_bond_features) for b in batch]
            elif bond_features_batch is not None:
                if len(batch) > 1:
                    raise NotImplementedError(
                        'Atom/bond descriptors are currently only supported with one molecule per input (i.e., number_of_molecules = 1).'
                        )
                batch = [mol2graph(mols=b, bond_features_batch=
                    bond_features_batch, overwrite_default_atom_features=
                    self.overwrite_default_atom_features,
                    overwrite_default_bond_features=self.
                    overwrite_default_bond_features) for b in batch]
            else:
                 batch = [mol2graph(b) for b in batch]
        """

        if self.use_input_features:
            features_batch = (
                paddle.to_tensor(data=np.stack(features_batch))
                .astype(dtype="float32")
                .to(self.device)
            )
            if self.features_only:
                return features_batch
        if self.atom_descriptors == "descriptor":
            if len(batch) > 1:
                raise NotImplementedError(
                    "Atom descriptors are currently only supported with one molecule per input (i.e., number_of_molecules = 1)."
                )
            encodings = [
                enc(ba, atom_descriptors_batch) for enc, ba in zip(self.encoder, batch)
            ]
        elif not self.reaction_solvent:
            encodings = [enc(ba) for enc, ba in zip(self.encoder, batch)]
        else:
            encodings = []
            for ba in batch:
                if ba.is_reaction:
                    encodings.append(self.encoder(ba))
                else:
                    encodings.append(self.encoder_solvent(ba))
        output = reduce(lambda x, y: paddle.concat(x=(x, y), axis=1), encodings)
        if self.use_input_features:
            if len(tuple(features_batch.shape)) == 1:
                features_batch = features_batch.reshape([1, -1])
            output = paddle.concat(x=[output, features_batch], axis=1)
        return output


def split(x, num_or_sections, axis=0):
    if isinstance(num_or_sections, int):
        return paddle.split(x, x.shape[axis] // num_or_sections, axis)
    else:
        return paddle.split(x, num_or_sections, axis)


def compute_pnorm(model: paddle.nn.Layer) -> float:
    """Compute the L2 norm of model parameters.

    Args:
        model: A Paddle model.

    Returns:
        float: L2 norm of all parameters.
    """
    return math.sqrt(sum([(p.norm().item() ** 2) for p in model.parameters()]))


def compute_gnorm(model: paddle.nn.Layer) -> float:
    """Compute the L2 norm of model gradients.

    Args:
        model: A Paddle model.

    Returns:
        float: L2 norm of all available gradients.
    """
    return math.sqrt(
        sum(
            [
                (p.grad.norm().item() ** 2)
                for p in model.parameters()
                if p.grad is not None
            ]
        )
    )


def param_count(model: paddle.nn.Layer) -> int:
    """Count the number of trainable parameters.

    Args:
        model: A Paddle model.

    Returns:
        int: Number of trainable parameters.
    """
    return sum(param.size for param in model.parameters() if not param.stop_gradient)


def param_count_all(model: paddle.nn.Layer) -> int:
    """Count the total number of parameters (trainable and frozen).

    Args:
        model: A Paddle model.

    Returns:
        int: Total number of parameters.
    """
    return sum(param.size for param in model.parameters())


def initialize_weights(model: paddle.nn.Layer) -> None:
    """Initialize model weights in place.

    Uses Constant for biases (1D) and XavierNormal for other parameters.

    Args:
        model: A Paddle model.
    """
    for param in model.parameters():
        if param.dim() == 1:
            init_Constant = paddle.nn.initializer.Constant(value=0)
            init_Constant(param)
        else:
            init_XavierNormal = paddle.nn.initializer.XavierNormal()
            init_XavierNormal(param)


def _unwrap_scalar(value: Union[float, Sequence[float]], name: str) -> float:
    """Unwrap a scalar or single-element sequence to a float."""
    if isinstance(value, (list, tuple)):
        if len(value) > 1:
            raise NotImplementedError(
                "NoamLR only supports a single scalar learning rate schedule, "
                f"got {len(value)} values for {name}."
            )
        value = value[0]
    return float(value)


class NoamLR(paddle.optimizer.lr.LRScheduler):
    """Noam learning rate scheduler with linear warmup and exponential decay.

    Learning rate increases linearly from `init_lr` to `max_lr` over
    `warmup_steps = int(warmup_epochs * steps_per_epoch)`, then decays
    exponentially to `final_lr` over the remaining steps, following Section 5.3
    of "Attention is All You Need".

    Args:
        warmup_epochs: Number of epochs to linearly increase LR (scalar or
            single-element sequence).
        total_epochs: Total number of epochs (scalar or single-element sequence).
        steps_per_epoch: Number of steps (batches) per epoch. Must be > 0.
        init_lr: Initial learning rate (scalar or single-element sequence).
        max_lr: Maximum learning rate reached at `warmup_steps` (scalar or
            single-element sequence).
        final_lr: Final learning rate reached at `total_steps` (scalar or
            single-element sequence). Must be > 0.
        last_epoch: Index of last step. Defaults to -1 so initialization sets
            step 0 to `init_lr`.
        verbose: Whether to print LR updates. Defaults to False.
        optimizer: Optional Paddle optimizer to update via `optimizer.set_lr(...)`
            on each `step()`.
    """

    def __init__(
        self,
        warmup_epochs: Union[float, int, Sequence[Union[float, int]]],
        total_epochs: Union[float, int, Sequence[Union[float, int]]],
        steps_per_epoch: int,
        init_lr: Union[float, Sequence[float]],
        max_lr: Union[float, Sequence[float]],
        final_lr: Union[float, Sequence[float]],
        last_epoch: int = -1,
        verbose: bool = False,
        optimizer: Optional[paddle.optimizer.Optimizer] = None,
    ):
        if steps_per_epoch <= 0:
            raise ValueError(f"steps_per_epoch must be > 0, got {steps_per_epoch}.")
        self.optimizer = optimizer
        self.warmup_epochs = _unwrap_scalar(warmup_epochs, "warmup_epochs")
        self.total_epochs = _unwrap_scalar(total_epochs, "total_epochs")
        self.init_lr = _unwrap_scalar(init_lr, "init_lr")
        self.max_lr = _unwrap_scalar(max_lr, "max_lr")
        self.final_lr = _unwrap_scalar(final_lr, "final_lr")
        self.steps_per_epoch = int(steps_per_epoch)
        self.warmup_steps = int(self.warmup_epochs * self.steps_per_epoch)
        self.total_steps = int(self.total_epochs * self.steps_per_epoch)

        if self.warmup_steps <= 0:
            raise ValueError(
                f"warmup_steps must be > 0, got {self.warmup_steps} "
                f"(warmup_epochs={self.warmup_epochs}, steps_per_epoch={self.steps_per_epoch})."
            )
        if self.total_steps <= self.warmup_steps:
            raise ValueError(
                f"total_steps must be > warmup_steps, got total_steps={self.total_steps}, "
                f"warmup_steps={self.warmup_steps}."
            )
        if self.init_lr < 0 or self.max_lr <= 0 or self.final_lr <= 0:
            raise ValueError(
                "Learning rates must satisfy init_lr >= 0, max_lr > 0, and final_lr > 0, "
                f"got init_lr={self.init_lr}, max_lr={self.max_lr}, final_lr={self.final_lr}."
            )

        self.linear_increment = (self.max_lr - self.init_lr) / self.warmup_steps
        self.exponential_gamma = (self.final_lr / self.max_lr) ** (
            1.0 / (self.total_steps - self.warmup_steps)
        )
        super().__init__(
            learning_rate=self.init_lr,
            last_epoch=last_epoch,
            verbose=verbose,
        )

    def get_lr(self) -> float:
        """Compute the scalar learning rate for the current step.

        Returns:
            float: Current learning rate.
        """
        step = self.last_epoch
        if step <= 0:
            return self.init_lr
        if step < self.warmup_steps:
            return self.init_lr + step * self.linear_increment
        if step == self.warmup_steps:
            return self.max_lr
        if step < self.total_steps:
            return self.max_lr * (self.exponential_gamma ** (step - self.warmup_steps))
        return self.final_lr

    def step(self, epoch: Optional[int] = None) -> None:
        """Advance scheduler by one step or jump to an explicit step.

        Args:
            epoch: Optional explicit step index.
        """
        super().step(epoch=epoch)
        if self.optimizer is not None:
            self.optimizer.set_lr(self.last_lr)


def activate_dropout(module: paddle.nn.Layer, dropout_prob: float):
    """Enable dropout during inference for uncertainty estimation.

    Sets `p` on dropout layers and forces train mode.

    Args:
        module: Module to potentially modify if it is a dropout layer.
        dropout_prob: Dropout probability in (0, 1).
    """
    if isinstance(module, paddle.nn.Dropout):
        module.p = dropout_prob
        module.train()


class MoleculeModel(paddle.nn.Layer):
    """Model with an MPN encoder followed by feed-forward layers.

    Args:
        cfg: Hydra `DictConfig` used to build internal `TrainArgs`.
    """

    def __init__(self, cfg: DictConfig):
        super(MoleculeModel, self).__init__()
        args = self.build_from_cfg(cfg)
        self.classification = args.dataset_type == "classification"
        self.multiclass = args.dataset_type == "multiclass"
        self.loss_function = args.loss_function
        if hasattr(args, "train_class_sizes"):
            self.train_class_sizes = args.train_class_sizes
        else:
            self.train_class_sizes = None
        if self.classification or self.multiclass:
            self.no_training_normalization = args.loss_function in [
                "cross_entropy",
                "binary_cross_entropy",
            ]
        self.output_size = args.num_tasks
        if self.multiclass:
            self.output_size *= args.multiclass_num_classes
        if self.loss_function == "mve":
            self.output_size *= 2
        if self.loss_function == "dirichlet" and self.classification:
            self.output_size *= 2
        if self.loss_function == "evidential":
            self.output_size *= 4
        if self.classification:
            self.sigmoid = paddle.nn.Sigmoid()
        if self.multiclass:
            self.multiclass_softmax = paddle.nn.Softmax(axis=2)
        if self.loss_function in ["mve", "evidential", "dirichlet"]:
            self.softplus = paddle.nn.Softplus()
        self.create_encoder(args)
        self.create_ffn(args)
        initialize_weights(self)

    def _make_args(
        self,
        dataset_type,
        epochs,
        use_gpu,
        fingerprint_type,
        property_name,
        train_smiles=None,
        train_fingerprints=None,
    ):

        # Create args
        arg_list = [
            "--data_path",
            "foo.csv",
            "--dataset_type",
            dataset_type,
            "--save_dir",
            "foo",
            "--epochs",
            str(epochs),
            "--quiet",
        ] + ([] if use_gpu else ["--no_cuda"])

        if fingerprint_type == "morgan":
            arg_list += ["--features_generator", "morgan"]
        elif fingerprint_type == "rdkit":
            arg_list += [
                "--features_generator",
                "rdkit_2d_normalized",
                "--no_features_scaling",
            ]
        elif fingerprint_type is None:
            pass
        else:
            raise ValueError(f'Fingerprint type "{fingerprint_type}" is not supported.')

        args = TrainArgs().parse_args(arg_list)
        args.task_names = [property_name]
        if train_smiles is not None:
            args.train_data_size = len(train_smiles)

        if fingerprint_type is not None and train_fingerprints is not None:
            args.features_size = train_fingerprints.shape[1]
        return args

    def build_from_cfg(self, cfg: DictConfig):
        args = self._make_args(
            dataset_type=cfg.DATA.dataset_type,  # "classification",
            epochs=cfg.TRAIN.epochs,  # 1,
            use_gpu=cfg.TRAIN.use_gpu,
            fingerprint_type=cfg.DATA.fingerprint_type,  # None,
            property_name=cfg.DATA.property_column,  # "antibiotic_activity"
            train_smiles=None,
            train_fingerprints=None,
        )
        return args

    def create_encoder(self, args: TrainArgs) -> None:
        """Create the message passing encoder for the model.

        Args:
            args: Model arguments in a `TrainArgs` instance.
        """
        self.encoder = MPN(args)
        if args.checkpoint_frzn is not None:
            if args.freeze_first_only:
                for param in list(self.encoder.encoder.children())[0].parameters():
                    param.stop_gradient = not False
            else:
                for param in self.encoder.parameters():
                    param.stop_gradient = not False

    def create_ffn(self, args: TrainArgs) -> None:
        """Create the feed-forward layers for the model.

        Args:
            args: Model arguments in a `TrainArgs` instance.
        """
        self.multiclass = args.dataset_type == "multiclass"
        if self.multiclass:
            self.num_classes = args.multiclass_num_classes
        if args.features_only:
            first_linear_dim = args.features_size
        else:
            if args.reaction_solvent:
                first_linear_dim = args.hidden_size + args.hidden_size_solvent
            else:
                first_linear_dim = args.hidden_size * args.number_of_molecules
            if args.use_input_features:
                first_linear_dim += args.features_size
        if args.atom_descriptors == "descriptor":
            first_linear_dim += args.atom_descriptors_size
        dropout = paddle.nn.Dropout(p=args.dropout)
        activation = get_activation_function(args.activation)
        if args.ffn_num_layers == 1:
            ffn = [
                dropout,
                paddle.nn.Linear(
                    in_features=first_linear_dim, out_features=self.output_size
                ),
            ]
        else:
            ffn = [
                dropout,
                paddle.nn.Linear(
                    in_features=first_linear_dim, out_features=args.ffn_hidden_size
                ),
            ]
            for _ in range(args.ffn_num_layers - 2):
                ffn.extend(
                    [
                        activation,
                        dropout,
                        paddle.nn.Linear(
                            in_features=args.ffn_hidden_size,
                            out_features=args.ffn_hidden_size,
                        ),
                    ]
                )
            ffn.extend(
                [
                    activation,
                    dropout,
                    paddle.nn.Linear(
                        in_features=args.ffn_hidden_size, out_features=self.output_size
                    ),
                ]
            )
        if args.dataset_type == "spectra":
            if args.spectra_activation == "softplus":
                spectra_activation = paddle.nn.Softplus()
            else:

                class nn_exp(paddle.nn.Layer):
                    def __init__(self):
                        super(nn_exp, self).__init__()

                    def forward(self, x):
                        return paddle.exp(x=x)

                spectra_activation = nn_exp()
            ffn.append(spectra_activation)
        self.ffn = paddle.nn.Sequential(*ffn)
        if args.checkpoint_frzn is not None:
            if args.frzn_ffn_layers > 0:
                for param in list(self.ffn.parameters())[0 : 2 * args.frzn_ffn_layers]:
                    param.stop_gradient = not False

    def fingerprint(
        self,
        batch: Union[
            List[List[str]],
            List[List[Chem.Mol]],
            List[List[Tuple[Chem.Mol, Chem.Mol]]],
            List[BatchMolGraph],
        ],
        features_batch: Optional[List[np.ndarray]] = None,
        atom_descriptors_batch: Optional[List[np.ndarray]] = None,
        atom_features_batch: Optional[List[np.ndarray]] = None,
        bond_features_batch: Optional[List[np.ndarray]] = None,
        fingerprint_type: str = "MPN",
    ) -> paddle.Tensor:
        """Return latent representations (fingerprints) from intermediate stages.

        Args:
            batch: List of lists of SMILES or RDKit molecules, or a list of `BatchMolGraph`.
            features_batch: Optional list of numpy arrays with additional features.
            atom_descriptors_batch: Optional list of numpy arrays with atom descriptors.
            atom_features_batch: Optional list of numpy arrays with atom features.
            bond_features_batch: Optional list of numpy arrays with bond features.
            fingerprint_type: Which latent representation to return. Supported: "MPN" (output of MPN) or
                "last_FFN" (input to the final readout layer).

        Returns:
            `paddle.Tensor`: Fingerprint vectors.

        Raises:
            ValueError: If `fingerprint_type` is unsupported.
        """
        if fingerprint_type == "MPN":
            return self.encoder(
                batch,
                features_batch,
                atom_descriptors_batch,
                atom_features_batch,
                bond_features_batch,
            )
        elif fingerprint_type == "last_FFN":
            return self.ffn[:-1](
                self.encoder(
                    batch,
                    features_batch,
                    atom_descriptors_batch,
                    atom_features_batch,
                    bond_features_batch,
                )
            )
        else:
            raise ValueError(f"Unsupported fingerprint type {fingerprint_type}.")

    def forward(
        self,
        batch: Dict[str, Any],
        features_batch: Optional[List[np.ndarray]] = None,
        atom_descriptors_batch: Optional[List[np.ndarray]] = None,
        atom_features_batch: Optional[List[np.ndarray]] = None,
        bond_features_batch: Optional[List[np.ndarray]] = None,
    ) -> Dict[str, paddle.Tensor]:
        """Run the model forward pass on input.

        Args:
            batch: Dictionary with keys `mol_batch`, `features_batch`,
                `atom_descriptors_batch`, `atom_features_batch`, `bond_features_batch`.
            features_batch: Unused (kept for API symmetry), see `batch`.
            atom_descriptors_batch: Unused, see `batch`.
            atom_features_batch: Unused, see `batch`.
            bond_features_batch: Unused, see `batch`.

        Returns:
            dict: `{"pred": tensor}` predictions (and transformed for special losses).
        """

        mol_batch = batch["mol_batch"]
        features_batch = batch["features_batch"]
        atom_descriptors_batch = batch["atom_descriptors_batch"]
        atom_features_batch = batch["atom_features_batch"]
        bond_features_batch = batch["bond_features_batch"]
        batch = mol_batch

        output = self.ffn(
            self.encoder(
                batch,
                features_batch,
                atom_descriptors_batch,
                atom_features_batch,
                bond_features_batch,
            )
        )
        if (
            self.classification
            and not (self.training and self.no_training_normalization)
            and self.loss_function != "dirichlet"
        ):
            output = self.sigmoid(output)
        if self.multiclass:
            output = output.reshape((tuple(output.shape)[0], -1, self.num_classes))
            if (
                not (self.training and self.no_training_normalization)
                and self.loss_function != "dirichlet"
            ):
                output = self.multiclass_softmax(output)
        if self.loss_function == "mve":
            means, variances = split(
                x=output, num_or_sections=tuple(output.shape)[1] // 2, axis=1
            )
            variances = self.softplus(variances)
            output = paddle.concat([means, variances], axis=1)

        if self.loss_function == "evidential":
            means, lambdas, alphas, betas = split(
                x=output, num_or_sections=tuple(output.shape)[1] // 4, axis=1
            )
            lambdas = self.softplus(lambdas)
            alphas = self.softplus(alphas) + 1
            betas = self.softplus(betas)
            output = paddle.concat(x=[means, lambdas, alphas, betas], axis=1)
        if self.loss_function == "dirichlet":
            output = paddle.nn.functional.softplus(x=output) + 1
        return {"pred": output}
