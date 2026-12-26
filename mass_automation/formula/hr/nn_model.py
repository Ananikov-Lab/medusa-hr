import inspect
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple, Type, Union

import numpy as np
import torch
from torch import nn

from .final_architectures import (
    LTTwoEncoders,
    MLP,
    SingleEncoder,
    TwoChannels,
    TwoEncoders,
)

DEFAULT_ELEMENTS = ["Pd", "Ni", "Cu", "Ir", "Ag", "Ru", "Cl", "Br"]

_REPO_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_MODELS_DIR = _REPO_ROOT / "data" / "models_hr" / "NNModels"
_DEFAULT_WEIGHTS_REL = "data/models_hr/NNModels/two_encoders_augmented_1.ckpt"

MODEL_REGISTRY: Dict[str, Tuple[Type[nn.Module], str]] = {
    "two_encoders_augmented": (LTTwoEncoders, "two_encoders_augmented_1.ckpt"),
    "two_encoders": (TwoEncoders, "two_encoders_best.pt"),
    "single_encoder": (SingleEncoder, "single_encoder_best.pt"),
    "two_channels": (TwoChannels, "two_channels_best.pt"),
    "mlp": (MLP, "mlp_best.pt"),
}

_CLASS_DEFAULT_WEIGHTS: Dict[Type[nn.Module], str] = {
    model_cls: filename for model_cls, filename in MODEL_REGISTRY.values()
}


def resolve_weights_path(weights: Union[str, Path]) -> Path:
    """Resolve model weights path relative to CWD or repository root."""
    candidate = Path(weights)
    if candidate.is_file():
        return candidate

    repo_candidate = _REPO_ROOT / candidate
    if repo_candidate.is_file():
        return repo_candidate

    raise FileNotFoundError(
        f"Model weights file not found: '{weights}' "
        f"(checked '{candidate.resolve()}' and '{repo_candidate}')."
    )


def _torch_load_cpu(weights_path: Path):
    """Load a PyTorch checkpoint/state_dict on CPU across PyTorch 1.x and 2.x."""
    kwargs = {"map_location": torch.device("cpu")}
    if "weights_only" in inspect.signature(torch.load).parameters:
        kwargs["weights_only"] = False
    return torch.load(str(weights_path), **kwargs)


def _instantiate_model(
    model_cls: Type[nn.Module],
    elements: Sequence[str],
    hparams: Optional[Dict] = None,
) -> nn.Module:
    """Instantiate a model architecture with the requested target element count."""
    sig = inspect.signature(model_cls.__init__)
    kwargs = {}
    if hparams:
        for key in ("channels", "p", "lr", "threshold"):
            if key in sig.parameters and key in hparams and hparams[key] is not None:
                kwargs[key] = hparams[key]
    if "elements_list" in sig.parameters:
        kwargs["elements_list"] = list(elements)
    elif "n_elements" in sig.parameters:
        kwargs["n_elements"] = len(elements)
    return model_cls(**kwargs)


def _infer_state_dict_n_elements(state_dict: Dict) -> Optional[int]:
    """Infer output element count from the final linear layer in a state_dict."""
    if not isinstance(state_dict, dict):
        return None
    for key in reversed(list(state_dict.keys())):
        if key.endswith(".weight"):
            tensor = state_dict[key]
            if hasattr(tensor, "ndim") and tensor.ndim == 2:
                return int(tensor.shape[0])
    return None


def calculate_features(
    masses: np.ndarray, ints: np.ndarray, normalize: bool = True
) -> np.ndarray:
    """
    Calculates features to make predictions using neural network models.

    Parameters
    ----------
    masses : np.ndarray
        m/z values of the peaks (between 2 and 25 peaks).
    ints : np.ndarray
        The intensities of the peaks.
    normalize : bool, default=True
        If True, divide intensities by their maximum so values lie in [0, 1].

    Returns
    -------
    np.ndarray
        The array of calculated features (length 75).
    """
    masses_arr = np.asarray(masses, dtype=np.float64).reshape(-1)
    ints_arr = np.asarray(ints, dtype=np.float64).reshape(-1)

    if masses_arr.size != ints_arr.size:
        raise ValueError(
            f"masses and ints must have the same length, got {masses_arr.size} and {ints_arr.size}."
        )
    if masses_arr.size < 2 or masses_arr.size > 25:
        raise ValueError(
            f"Isotopic distribution must contain between 2 and 25 peaks, got {masses_arr.size}."
        )
    if not (np.all(np.isfinite(masses_arr)) and np.all(np.isfinite(ints_arr))):
        raise ValueError("masses and ints must contain only finite numbers.")
    if np.any(ints_arr < 0):
        raise ValueError("Peak intensities must be non-negative.")

    if np.any(np.diff(masses_arr) < 0):
        order = np.argsort(masses_arr)
        masses_arr = masses_arr[order]
        ints_arr = ints_arr[order]

    if normalize:
        max_int = float(np.max(ints_arr))
        if max_int <= 0:
            raise ValueError("Peak intensities must contain at least one positive value.")
        ints_arr = ints_arr / max_int

    dif_mas = np.diff(masses_arr)
    sample = np.zeros(50, dtype=np.float32)
    mas = np.zeros(25, dtype=np.float64)

    li = len(ints_arr)
    lm = li - 1
    i_center = (li + 1) // 2 - 1
    i_start = 12 - i_center
    i_finish = 12 + (li // 2)

    mas[i_start : i_finish + 1] = masses_arr / 1000.0
    sample[i_start : i_finish + 1] = ints_arr

    m_center = lm // 2 - 1
    m_start = 36 - m_center
    m_finish = 36 + (lm + 1) // 2

    sample[m_start : m_finish + 1] = dif_mas
    features = np.concatenate([sample, mas])

    return features


class ElementClassifier(nn.Module):
    def __init__(
        self,
        Model: Union[Type[nn.Module], str] = LTTwoEncoders,
        weights: Optional[Union[str, Path]] = None,
        elements: Optional[Sequence[str]] = None,
    ):
        super().__init__()

        if isinstance(Model, str):
            key = Model.strip().lower()
            if key not in MODEL_REGISTRY:
                available = ", ".join(MODEL_REGISTRY.keys())
                raise ValueError(
                    f"Unknown model '{Model}'. Available models: {available}."
                )
            model_cls, default_filename = MODEL_REGISTRY[key]
            if weights is None:
                weights = _DEFAULT_MODELS_DIR / default_filename
        else:
            model_cls = Model
            if weights is None:
                default_filename = _CLASS_DEFAULT_WEIGHTS.get(model_cls)
                if default_filename is not None:
                    weights = _DEFAULT_MODELS_DIR / default_filename
                else:
                    weights = _DEFAULT_WEIGHTS_REL

        weights_path = resolve_weights_path(weights)
        resolved_elements = list(elements) if elements is not None else list(DEFAULT_ELEMENTS)

        checkpoint = _torch_load_cpu(weights_path)
        if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
            hparams = (
                checkpoint.get("hyper_parameters")
                or checkpoint.get("hyperparameters")
                or {}
            )
            ckpt_elements = hparams.get("elements_list")
            if elements is None and ckpt_elements:
                resolved_elements = list(ckpt_elements)
        else:
            state_dict = checkpoint
            hparams = {}

        inferred_n = _infer_state_dict_n_elements(state_dict)
        if inferred_n is not None and inferred_n != len(resolved_elements):
            raise ValueError(
                f"Model weights '{weights_path}' predict {inferred_n} element(s), "
                f"but {len(resolved_elements)} element name(s) were configured "
                f"({', '.join(resolved_elements)}). Pass matching --elements / elements=..."
            )

        self.model = _instantiate_model(model_cls, resolved_elements, hparams=hparams)
        try:
            self.model.load_state_dict(state_dict)
        except (RuntimeError, TypeError, AttributeError) as load_err:
            if hasattr(model_cls, "load_from_checkpoint") and isinstance(checkpoint, dict) and "pytorch-lightning_version" in checkpoint:
                try:
                    self.model = model_cls.load_from_checkpoint(
                        str(weights_path), map_location=torch.device("cpu")
                    )
                except Exception as fallback_err:
                    raise RuntimeError(
                        f"Failed to load checkpoint '{weights_path}': {load_err}"
                    ) from fallback_err
            else:
                raise RuntimeError(
                    f"Failed to load weights '{weights_path}' into {model_cls.__name__}: {load_err}"
                ) from load_err

        model_n_elements = getattr(self.model, "n_elements", None)
        if model_n_elements is not None and int(model_n_elements) != len(resolved_elements):
            raise ValueError(
                f"Loaded model expects {model_n_elements} element(s), "
                f"but {len(resolved_elements)} element name(s) were configured."
            )

        self.model.eval()
        self.elements = resolved_elements
        self.weights_path = weights_path

    def predict_proba(
        self, isodistribution: Tuple[np.ndarray, np.ndarray]
    ) -> Dict[str, float]:
        """
        Predicts the presence probabilities of target elements by isotopic distribution.

        Parameters
        ----------
        isodistribution : tuple of array-like
            The isotopic distribution as ``(masses, intensities)``.

        Returns
        -------
        dict
            Mapping of element symbol to predicted probability.
        """
        masses, ints = isodistribution
        features = calculate_features(masses, ints, normalize=True).reshape(-1, 75)
        features_tensor = torch.from_numpy(features).to(torch.float32)

        with torch.no_grad():
            self.pred_prob = torch.sigmoid(self.model(features_tensor)).reshape(-1)

        return {
            elem: float(prob)
            for elem, prob in zip(self.elements, self.pred_prob.cpu().numpy())
        }

    def predict(
        self,
        isodistribution: Tuple[np.ndarray, np.ndarray],
        threshold: float = 0.5,
    ) -> Dict[str, int]:
        """
        Predicts binary element presence by isotopic distribution.

        Parameters
        ----------
        isodistribution : tuple of array-like
            The isotopic distribution as ``(masses, intensities)``.
        threshold : float, default=0.5
            Decision threshold applied to predicted probabilities.

        Returns
        -------
        dict
            Mapping of element symbol to 1 (present) or 0 (absent).
        """
        probas = self.predict_proba(isodistribution)
        self.prediction = torch.tensor(
            [1 if prob >= threshold else 0 for prob in probas.values()],
            dtype=torch.int32,
        )
        return {
            elem: int(prob >= threshold)
            for elem, prob in probas.items()
        }


# for test
# It should predict presence of Br
if __name__ == "__main__":
    masses = np.array(
        (
            396.0481505062103,
            397.05459210732226,
            398.04022019231223,
            399.05304547605556,
            400.04995189577363,
        )
    )
    ints = np.array((1.0, 0.2205348, 0.98608446, 0.21574354, 0.026254399))
    isodistribution = (masses, ints)

    clf = ElementClassifier()
    print(clf.predict_proba(isodistribution))
    print(clf.predict(isodistribution))
