"""Linearbot microwave experiment configs for cosmos-policy.

Architecturally identical to the YAM cube-stacking config (state_t=11,
chunk_size=50, single third-person + two wrist cameras) BUT the
action/proprio head is 15-DOF instead of 14-DOF — bimanual YAM (2x7) plus
the linear rail joint.

Note: action_dim / proprio_dim are NOT set here. They come from the global
constants in `cosmos_policy/constants.py`. To make this config train or
deploy at 15-DOF you must trigger the LINEARBOT branch of
`detect_robot_platform()`. The auto-detection picks LINEARBOT whenever
`linearbot` appears anywhere in `sys.argv`, which is satisfied as long as
the experiment name below contains `linearbot`. You can also force it
explicitly via the `COSMOS_ROBOT_PLATFORM=LINEARBOT` env var.

For inference-only runs the dataset is never iterated; the ALOHADataset
reference is kept purely so the LazyConfig inheritance chain stays intact.
Override `model.ckpt_path` via `--ckpt_path` on the deploy.py CLI.
"""

import os

from hydra.core.config_store import ConfigStore
from torch.utils.data import DataLoader, DistributedSampler
from megatron.core import parallel_state

from cosmos_policy._src.imaginaire.lazy_config import LazyCall as L
from cosmos_policy._src.imaginaire.lazy_config import LazyDict
from cosmos_policy._src.imaginaire.utils import log
from cosmos_policy.datasets.aloha_dataset import ALOHADataset
from cosmos_policy.models.policy_video2world_model import CosmosPolicyVideo2WorldModel
from cosmos_policy.modules.hybrid_edm_sde import HybridEDMSDE

BASE_DATASETS_DIR = os.environ.get("BASE_DATASETS_DIR", ".")

# --------------------------------------------------------------------------- #
# Training dataset (only relevant for recreating the training config;         #
# deploy.py never touches the dataloader).                                    #
# --------------------------------------------------------------------------- #
linearbot_microwave_dataset = L(ALOHADataset)(
    data_dir=os.path.join(BASE_DATASETS_DIR, "Linearbot-Microwave", "preprocessed"),
    t5_text_embeddings_path=os.path.join(
        BASE_DATASETS_DIR, "Linearbot-Microwave", "preprocessed", "t5_embeddings.pkl"
    ),
    chunk_size=50,
    use_image_aug=True,
    use_stronger_image_aug=True,
    use_proprio=True,
    normalize_proprio=True,
    normalize_actions=True,
    num_duplicates_per_image=4,
    treat_demos_as_success_rollouts=True,
    demonstration_sampling_prob=0.5,
    success_rollout_sampling_prob=0.5,
    return_value_function_returns=True,
    gamma=0.998,
)

# --------------------------------------------------------------------------- #
# Training config (for reference / re-training). Inherits the 2B-480p ALOHA   #
# architecture block from the base libero config.                             #
# --------------------------------------------------------------------------- #
cosmos_predict2_2b_480p_linearbot_microwave = LazyDict(
    dict(
        defaults=[
            "/experiment/cosmos_predict2_2b_480p_libero",
            "_self_",
        ],
        scheduler=dict(
            cycle_lengths=[20000, 100000000000000],
            warm_up_steps=[2000, 0],
            f_start=[1e-6, 0.06],
            f_max=[1.0, 0.06],
            f_min=[0.3, 0.06],
        ),
        model=L(CosmosPolicyVideo2WorldModel)(
            config=dict(
                # Latent temporal layout:
                # blank, proprio, left wrist, right wrist, primary,
                # action, future proprio, future left wrist,
                # future right wrist, future primary, value
                state_t=11,
                min_num_conditional_frames=5,
                max_num_conditional_frames=5,
                tokenizer=dict(
                    chunk_duration=41,
                ),
            ),
        ),
        dataloader_train=L(DataLoader)(
            num_workers=12,
            persistent_workers=True,
            pin_memory=True,
            dataset=linearbot_microwave_dataset,
            sampler=L(DistributedSampler)(
                dataset=linearbot_microwave_dataset,
                num_replicas=L(parallel_state.get_data_parallel_world_size)(),
                rank=L(parallel_state.get_data_parallel_rank)(),
                shuffle=True,
                seed=0,
            ),
            batch_size=25,
            drop_last=True,
        ),
        job=dict(
            group="cosmos_v2_finetune",
            name="cosmos_predict2_2b_480p_linearbot_microwave",
        ),
    )
)

# --------------------------------------------------------------------------- #
# Inference-only variant. Only this one is actually used by deploy.py.        #
# --------------------------------------------------------------------------- #
cosmos_predict2_2b_480p_linearbot_microwave__inference_only = LazyDict(
    dict(
        defaults=[
            "/experiment/cosmos_predict2_2b_480p_linearbot_microwave",
            "_self_",
        ],
        model=L(CosmosPolicyVideo2WorldModel)(
            config=dict(
                sde=L(HybridEDMSDE)(
                    sigma_max=80,
                    sigma_min=4,
                )
            )
        ),
        job=dict(
            group="cosmos_v2_inference",
            name="cosmos_predict2_2b_480p_linearbot_microwave__inference_only",
        ),
    )
)


def register_configs():
    cs = ConfigStore.instance()
    for _item in [
        cosmos_predict2_2b_480p_linearbot_microwave,
        cosmos_predict2_2b_480p_linearbot_microwave__inference_only,
    ]:
        experiment_name = _item["job"]["name"]
        log.info(f"Registering experiment: {experiment_name}")
        cs.store(
            group="experiment",
            package="_global_",
            name=experiment_name,
            node=_item,
        )
