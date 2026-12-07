"""Design constants for the Omega Memory/Reasoning API.

This file is intentionally non-runtime. Implementation belongs to a later phase.
"""

MEMORY_STATE_FIELDS = [
    "ssm_state",
    "conv_cache",
    "hrr_mem",
    "swa_cache",
    "hrr_role",
    "hrr_x",
]

MEMORY_STATE_REQUIREMENTS = {
    "explicit_object": True,
    "reset_per_sequence": True,
    "cross_chunk_persistence": True,
    "serializable_to_cpu": True,
    "detached_step_forbidden_in_forward": True,
    "complex_gradient_retention": True,
}

RECURRENT_REASONING_REQUIREMENTS = {
    "fixed_iteration_mode": True,
    "configurable_budget": True,
    "per_loop_adapters": True,
    "compute_accounting": True,
    "separately_trainable_halting_controller": True,
}