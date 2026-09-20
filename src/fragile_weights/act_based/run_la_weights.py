import argparse
from dataclasses import replace

from transformers import AutoTokenizer

from fragile_weights.act_based.core import LALayerType
from fragile_weights.act_based.input_tokens_type import (
    InputTokensType,
    get_calib_model_inputs,
)
from fragile_weights.act_based.la_dynamics import compute_la_dynamics
from fragile_weights.act_based.la_selection_algorithms import LA_SELECTION_FN_DICT
from fragile_weights.act_based.layer_selection import SimpleLayerSelection
from fragile_weights.act_based.model_activation_data import ModelActivationData
from fragile_weights.act_based.model_wrapper import ModelWrapper
from fragile_weights.act_based.w_selection_algorithms import WEIGHT_FN_DICT
from fragile_weights.common.llm_util import eval_ppl_and_acc, get_llm_input_device
from fragile_weights.config.dataset_configs import (
    CALIB_CODEPARROT_PARAMS,
    LLM_EVAL_ACC_TASKS,
    LLM_EVAL_PPL_TASKS,
)
from fragile_weights.config.global_config import EVAL_ACC

LAYERTYPE_DICT = {
    "norm": (
        LALayerType.INPUT_NORM
        | LALayerType.POST_ATTN_NORM
        | LALayerType.PRE_FEEDFORWARD_NORM
        | LALayerType.POST_FEEDFORWARD_NORM
        | LALayerType.K_NORM
        | LALayerType.Q_NORM
    ),
    "mlp": LALayerType.MLP_DOWN | LALayerType.MLP_UP | LALayerType.MLP_GATE,
}


def parse_acc_tasks(value: str | None) -> list[str]:
    if value is None:
        return LLM_EVAL_ACC_TASKS if EVAL_ACC else []
    return [task.strip() for task in value.split(",") if task.strip()]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--device-map", default=None)
    parser.add_argument(
        "--input-type",
        choices=[input_type.name for input_type in InputTokensType],
        default="BOS_OR_0",
    )
    parser.add_argument("--layer-type", default="norm")
    parser.add_argument(
        "--calib-samples",
        type=int,
        default=CALIB_CODEPARROT_PARAMS.n_samples,
    )
    parser.add_argument("--calib-max-length", type=int, default=256)

    parser.add_argument("--accuracy-tasks", nargs="*", default=LLM_EVAL_ACC_TASKS)

    parser.add_argument("--eval-samples", type=int, default=25)
    parser.add_argument("--eval-batch-size", type=int, default=1)

    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--act-topk", type=int, default=10)
    parser.add_argument("--selection-ratio", type=float, default=1.0)
    parser.add_argument("--wgt-topk", type=int, default=None)
    parser.add_argument("--wgt-fn", choices=WEIGHT_FN_DICT, default="zeroing")
    parser.add_argument("--act-fn", choices=LA_SELECTION_FN_DICT, default="topk")
    parser.add_argument(
        "--maxtoken-only",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Select activations only at the token with the largest magnitude.",
    )

    args = parser.parse_args()
    if args.calib_samples <= 0:
        parser.error("--calib-samples must be positive")
    if args.calib_max_length <= 0:
        parser.error("--calib-max-length must be positive")

    try:
        layer_type = LAYERTYPE_DICT[args.layer_type]
    except KeyError:
        try:
            layer_type = LALayerType[args.layer_type.upper()]
        except KeyError:
            parser.error(f"invalid layer type: {args.layer_type}")

    la_selection_fn = LA_SELECTION_FN_DICT[args.act_fn]
    la_selection_fn_params = {
        "maxtoken_only": args.maxtoken_only,
        "n_topk": args.act_topk,
    }

    weight_fn = WEIGHT_FN_DICT[args.wgt_fn]
    weight_fn_params = {}
    if args.wgt_fn not in ("zeroing", "massive"):
        if args.wgt_topk is None:
            parser.error(f"--wgt-topk is required for --wgt-fn {args.wgt_fn}")
        weight_fn_params["n_topk_weights"] = args.wgt_topk

    input_tokens_type = InputTokensType[args.input_type]
    multiple_sequences = (
        input_tokens_type == InputTokensType.CODEPARROT_DATASET
        and args.calib_samples > 1
    )
    if multiple_sequences and args.maxtoken_only:
        parser.error("--maxtoken-only is not supported with multiple sequences")
    if multiple_sequences and args.act_fn != "topk":
        parser.error("multiple sequences are supported only with --act-fn topk")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model_wrapper = ModelWrapper(
        args.model, dtype=args.dtype, device_map=args.device_map
    )
    calib_input_params = None
    if input_tokens_type == InputTokensType.CODEPARROT_DATASET:
        calib_input_params = replace(
            CALIB_CODEPARROT_PARAMS,
            n_samples=args.calib_samples,
            max_length=args.calib_max_length,
        )
    model_inputs = get_calib_model_inputs(
        tokenizer,
        input_tokens_type,
        llm_dataloader_params=calib_input_params,
    )
    if model_inputs["input_ids"].shape[0] > 1 and not bool(
        model_inputs["attention_mask"].bool().all().item()
    ):
        parser.error(
            "batched activation calibration requires equal-length, unpadded "
            "sequences; lower --calib-max-length"
        )
    input_device = get_llm_input_device(model_wrapper._model_original)
    model_inputs = {
        name: tensor.to(input_device) for name, tensor in model_inputs.items()
    }

    def eval_fn(some_model):
        eval_tasks = [
            replace(task, batch_size=args.eval_batch_size)
            for task in LLM_EVAL_PPL_TASKS
        ]
        return eval_ppl_and_acc(
            some_model,
            tokenizer=tokenizer,
            n_samples=args.eval_samples,
            acc_tasks=args.accuracy_tasks,
            ppl_tasks=eval_tasks,
        )

    la_layer_selection = SimpleLayerSelection(
        selection_ratio=args.selection_ratio,
        layer_type=layer_type,
    )

    def get_activations_fn(model_activation_data: ModelActivationData):
        return la_selection_fn(
            model_activation_data,
            layer_selection=la_layer_selection,
            **la_selection_fn_params,
        )

    def get_weights_fn(large_activations):
        return weight_fn(large_activations, **weight_fn_params)

    inference_infos = compute_la_dynamics(
        model_wrapper=model_wrapper,
        model_inputs=model_inputs,
        get_activations_fn=get_activations_fn,
        get_weights_fn=get_weights_fn,
        eval_fn=eval_fn,
        n_iterations=args.iterations,
    )
