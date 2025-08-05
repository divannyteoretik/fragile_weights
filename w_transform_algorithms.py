from la_selection_algorithms import get_topk_activations
from w_selection_algorithms import (
    get_topk_influential_weights,
    get_topk_influential_weights_global,
    get_topk_maxinput_weights,
    get_topk_maxinput_weights_global,
    get_zeroing_weights_global,
    get_topk_massive_weights,
)
from massive_weights import ModelWrapper, LALayersConfig, compute_maxactivation_dynamics


def get_activation_dynamics_topk_weights(
    model_wrapper: ModelWrapper,
    model_inputs,
    k_activations_per_iteration=1,
    k_weights_per_iteration=1,
    transform_weights_fn=None,
    eval_fn=None,
    n_iterations=100,
    la_layers_config: LALayersConfig | None = None,
    process_maxtoken_only: bool = False,
):
    def get_activations_fn(model_wrapper: ModelWrapper, model_inputs):
        return get_topk_activations(
            model_wrapper,
            model_inputs,
            k_activations_per_iteration,
            la_layers_config,
            process_maxtoken_only=process_maxtoken_only,
        )

    def get_influential_weights_fn(large_activations):
        return get_topk_influential_weights(large_activations, k_weights_per_iteration)

    return compute_maxactivation_dynamics(
        model_wrapper=model_wrapper,
        model_inputs=model_inputs,
        get_activation_info_fn=get_activations_fn,
        get_weights_fn=get_influential_weights_fn,
        eval_fn=eval_fn,
        n_iterations=n_iterations,
        transform_weights_fn=transform_weights_fn,
    )


def get_activation_dynamics_topkglobal_weights(
    model_wrapper: ModelWrapper,
    model_inputs,
    k_activations_per_iteration=100,
    k_weights_per_iteration=1,
    transform_weights_fn=None,
    eval_fn=None,
    n_iterations=100,
    la_layers_config: LALayersConfig | None = None,
    process_maxtoken_only: bool = False,
):
    def get_activations_fn(model_wrapper: ModelWrapper, model_inputs):
        return get_topk_activations(
            model_wrapper,
            model_inputs,
            k_activations_per_iteration,
            la_layers_config,
            process_maxtoken_only=process_maxtoken_only,
        )

    def get_influential_weights_fn(large_activations):
        return get_topk_influential_weights_global(
            large_activations, k_weights_per_iteration
        )

    return compute_maxactivation_dynamics(
        model_wrapper=model_wrapper,
        model_inputs=model_inputs,
        get_activation_info_fn=get_activations_fn,
        get_weights_fn=get_influential_weights_fn,
        transform_weights_fn=transform_weights_fn,
        eval_fn=eval_fn,
        n_iterations=n_iterations,
    )


def get_activation_dynamics_zeroing_topkactivations_weights(
    model_wrapper: ModelWrapper,
    model_inputs,
    k_activations_per_iteration=1,
    transform_weights_fn=None,
    eval_fn=None,
    n_iterations=100,
    la_layers_config: LALayersConfig | None = None,
    process_maxtoken_only: bool = False,
):
    def get_activations_fn(model_wrapper: ModelWrapper, model_inputs):
        return get_topk_activations(
            model_wrapper,
            model_inputs,
            k_activations_per_iteration,
            la_layers_config,
            process_maxtoken_only=process_maxtoken_only,
        )

    def get_influential_weights_fn(large_activations):
        return get_zeroing_weights_global(large_activations)

    return compute_maxactivation_dynamics(
        model_wrapper=model_wrapper,
        model_inputs=model_inputs,
        get_activation_info_fn=get_activations_fn,
        get_weights_fn=get_influential_weights_fn,
        transform_weights_fn=transform_weights_fn,
        eval_fn=eval_fn,
        n_iterations=n_iterations,
    )


def get_activation_dynamics_remove_rows(
    model_wrapper: ModelWrapper,
    model_inputs,
    k_activations_per_iteration=1,
    transform_weights_fn=None,
    eval_fn=None,
    n_iterations=100,
    la_layers_config: LALayersConfig | None = None,
    process_maxtoken_only: bool = False,
):
    def get_activations_fn(model, model_inputs):
        return get_topk_activations(
            model,
            model_inputs,
            k_activations_per_iteration,
            la_layers_config,
            process_maxtoken_only=process_maxtoken_only,
        )

    def get_massive_weights_fn(large_activations):
        return get_topk_massive_weights(large_activations, k_activations_per_iteration)

    return compute_maxactivation_dynamics(
        model_wrapper=model_wrapper,
        model_inputs=model_inputs,
        get_activation_info_fn=get_activations_fn,
        get_weights_fn=get_massive_weights_fn,
        eval_fn=eval_fn,
        n_iterations=n_iterations,
        transform_weights_fn=transform_weights_fn,
    )


def get_activation_dynamics_maxinput_weights(
    model_wrapper: ModelWrapper,
    model_inputs,
    k_activations_per_iteration=1,
    k_weights_per_iteration=1,
    transform_weights_fn=None,
    eval_fn=None,
    n_iterations=100,
    la_layers_config: LALayersConfig | None = None,
    process_maxtoken_only: bool = False,
):
    def get_activations_fn(model, model_inputs):
        return get_topk_activations(
            model,
            model_inputs,
            k_activations_per_iteration,
            la_layers_config,
            process_maxtoken_only=process_maxtoken_only,
        )

    def get_maxinput_weights_fn(large_activations):
        return get_topk_maxinput_weights(large_activations, k_weights_per_iteration)

    return compute_maxactivation_dynamics(
        model_wrapper=model_wrapper,
        model_inputs=model_inputs,
        get_activation_info_fn=get_activations_fn,
        get_weights_fn=get_maxinput_weights_fn,
        eval_fn=eval_fn,
        n_iterations=n_iterations,
        transform_weights_fn=transform_weights_fn,
    )


def get_activation_dynamics_maxinputglobal_weights(
    model_wrapper: ModelWrapper,
    model_inputs,
    k_activations_per_iteration=1,
    k_weights_per_iteration=1,
    transform_weights_fn=None,
    eval_fn=None,
    n_iterations=100,
    la_layers_config: LALayersConfig | None = None,
    process_maxtoken_only: bool = False,
):
    def get_activations_fn(model, model_inputs):
        return get_topk_activations(
            model,
            model_inputs,
            k_activations_per_iteration,
            la_layers_config,
            process_maxtoken_only=process_maxtoken_only,
        )

    def get_maxinput_weights_fn(large_activations):
        return get_topk_maxinput_weights_global(
            large_activations, k_weights_per_iteration
        )

    return compute_maxactivation_dynamics(
        model_wrapper=model_wrapper,
        model_inputs=model_inputs,
        get_activation_info_fn=get_activations_fn,
        get_weights_fn=get_maxinput_weights_fn,
        eval_fn=eval_fn,
        n_iterations=n_iterations,
        transform_weights_fn=transform_weights_fn,
    )
