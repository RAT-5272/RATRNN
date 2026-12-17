from dataclasses import dataclass, field
import os


# SETTINGS
# SETTINGS
# SETTINGS
# SETTINGS
# SETTINGS
@dataclass(frozen=True)
class Config:
	"""
	Global or general configuration settings
	"""
	# Base model
	BASE_MODEL: str = "Qwen/Qwen3-8B"

	# Save paths
	MODEL_SAVE_PATH: str = os.path.expanduser("~/RATRNN/Model") # ~/RATRNN/Model, to enable fast loading
	CHECKPOINT_SAVE_PATH: str = "/mnt/f/Coding/AI/RATRNN_Checkpoints" # /mnt/f/Coding/AI/RATRNN_Checkpoints, so it doesn't flood my L (Linux) partition, it's only 100 GB
	TRAINING_DATA_PATH: str = os.path.expanduser("~/RATRNN/TrainingData") # ~/RATRNN/TrainingData
	DATASET_CACHE_PATH: str = os.path.expanduser("~/RATRNN/TrainingData/Cache") # ~/RATRNN/TrainingData
	FINE_TUNING_FOLDER_NAME: str = "FineTuning" # Bit of a hacky fix but okay.

	LOAD_IN_4BIT: bool = True # QLoRA bit mode (4 / 8)
	LOAD_IN_8BIT: bool = False

	# Paged optimizer states can move between VRAM and system RAM under memory pressure.
	USE_RAM_OFFLOAD: bool = True
	WARN_ON_RAM_OFFLOAD: bool = True

	# System
	SEED: int = 42

@dataclass(frozen=True)
class TrainingConfig:
	"""
	Settings purely used in the trainer
	"""
	MAX_SEQ_LENGTH: int = 16384
	LABEL_SMOOTHING: float = 0.03

	# LoRA config
	LORA_R: int = 32
	LORA_ALPHA: int = 64
	LORA_DROPOUT: float = 0.0

	LORA_TARGET_MODULES: tuple[str, ...] = (
		"q_proj", "k_proj", "v_proj", "o_proj",
		"gate_proj", "up_proj", "down_proj"
	)

	# Precision
	USE_BF16: bool = True

	# Training
	BATCH_SIZE: int = 1
	GRAD_ACCUM: int = 12

	# Multi-stage training
	TRAINING_STAGES: tuple[str, ...] = (
		"Stage1"
	)

@dataclass(frozen=True)
class InferenceConfig:
	MAX_SEQ_LENGTH: int = 4096
	MAX_OUTPUT_TOKENS: int = 256
	MAX_MESSAGE_HISTORY: int = 20

	LOAD_IN_4BIT: bool = False # QLoRA bit mode (4 / 8)
	LOAD_IN_8BIT: bool = False



# STAGE PRESET
# STAGE PRESET
# STAGE PRESET
# STAGE PRESET
# STAGE PRESET
@dataclass(frozen=True)
class StageConfig:
	NAME: str = "Stage"

	MESSAGE_HISTORY_LENGTH: int = 10
	MAX_LENGTH_BIAS: float = 0.2 # 0-1, controls the percentage of data that is at a certain message history length. E.g.
	# - MAX_LENGTH_BIAS = 1, so only message histories with a lengt of MESSAGE_HISTORY_LENGTH are used
	# - MAX_LENGTH_BIAS = 0.5, the chance is different for each value, is a blend between 1 and 0, using a math formula
	# - MAX_LENGTH_BIAS = 0, so all message histories have an equal chance to be used (1/MESSAGE_HISTORY_LENGTH to preserve scale)

	TARGET_SAMPLES_PER_MESSAGE: int = 5 # The amount of training data samples to create for each message, a simple multiplier. Works alongside MAX_LENGTH_BIAS

	DATASET_SCALE: float = 1 # Works best when 0-1, simply multiplies the chance of something to make it in the dataset by this value.

	# Absolute is there whe contents are just percentages of each dataset (if over 1, will duplicate parts)
	# Relative is where the contents are based off of the smallest size (sum to 100%)
	# Both get added together afterwards WARNING: potential duplicated data
	ABSOLUTE_DATASET_CONTENTS: dict = field(default_factory=lambda: {
		"AllUserMessages": 0,
		"MyMessages": 0,
		"FineTuning": 1
	})
	
	RELATIVE_DATASET_CONTENTS: dict = field(default_factory=lambda: {
		"AllUserMessages": 0.8,
		"MyMessages": 0.2,
		"FineTuning": 0
	})

	FULL_FINE_TUNING_DATASET: bool = True # If true, will not delete any entries from the fine tuning dataset

	TRAINING_MODE: str = "FullConversation" # "FullConversation" | "AssistantOnly" | "MostRecent"
	# FullConversation: Trains EVERY message token, except for messages sent by the "system" and "tool" roles,   role learning issues but fastest information gathering
	# AssistantOnly: Trains ONLY on assistant messages,   potential overfit risk
	# MostRecent: Trains ONLY on the final assistant message, most stable,   slowest learning

	BASE_TOKEN_WEIGHTS: dict = field(default_factory=lambda: { # By role
		"system": 0,
		"tool": 0,
		"user": 0.4,
		"assistant": 1
	})
	TOKEN_DECAY_RATE: float = 0 # 0-1, 0 for all tokens to keep their original weight, 1 will decay token values based off of recency

	LR: float = 2e-4
	EPOCHS: int = 1
	



















# TRAINING STAGES
# TRAINING STAGES
# TRAINING STAGES
# TRAINING STAGES
# TRAINING STAGES
Stage1 = StageConfig(
	NAME = "'Pre'training",

	MESSAGE_HISTORY_LENGTH = 20,
	MAX_LENGTH_BIAS = 0.2,
	TARGET_SAMPLES_PER_MESSAGE = 2,

	DATASET_SCALE = 0.05,

	ABSOLUTE_DATASET_CONTENTS = {
		"AllUserMessages": 1,
		"MyMessages": 1,
		"FineTuning": 1
	},
	RELATIVE_DATASET_CONTENTS = {
		"AllUserMessages": 0,
		"MyMessages": 0,
		"FineTuning": 0
	},

	FULL_FINE_TUNING_DATASET = True,

	TRAINING_MODE = "FullConversation",
	BASE_TOKEN_WEIGHTS = {"system": 0, "tool": 0, # By role
		"user": 0.4,
		"assistant": 1
	},
	TOKEN_DECAY_RATE = 0,

	LR= 1e-4,
	EPOCHS = 1
)

Stage2 = StageConfig(
	NAME = "Me Only",

	MESSAGE_HISTORY_LENGTH = 25,
	MAX_LENGTH_BIAS = 0.7,
	TARGET_SAMPLES_PER_MESSAGE = 3,

	DATASET_SCALE = 0.001,

	ABSOLUTE_DATASET_CONTENTS = {
		"AllUserMessages": 0.02,
		"MyMessages": 1,
		"FineTuning": 2
	},
	RELATIVE_DATASET_CONTENTS = {
		"AllUserMessages": 0,
		"MyMessages": 0,
		"FineTuning": 0
	},

	FULL_FINE_TUNING_DATASET = True,

	TRAINING_MODE = "FullConversation",
	BASE_TOKEN_WEIGHTS = {"system": 0, "tool": 0, # By role
		"user": 0.0,
		"assistant": 1
	},
	TOKEN_DECAY_RATE = 0,

	LR= 2e-5,
	EPOCHS = 1
)

Stage3 = StageConfig(
	NAME = "Finetuning",

	MESSAGE_HISTORY_LENGTH = 25,
	MAX_LENGTH_BIAS = 0.7,
	TARGET_SAMPLES_PER_MESSAGE = 10,

	DATASET_SCALE = 1,

	ABSOLUTE_DATASET_CONTENTS = {
		"AllUserMessages": 0,
		"MyMessages": 0.01,
		"FineTuning": 1
	},
	RELATIVE_DATASET_CONTENTS = {
		"AllUserMessages": 0,
		"MyMessages": 0,
		"FineTuning": 0
	},

	FULL_FINE_TUNING_DATASET = True,

	TRAINING_MODE = "AssistantOnly",
	BASE_TOKEN_WEIGHTS = {"system": 0, "tool": 0, # By role
		"user": 0.0,
		"assistant": 1
	},
	TOKEN_DECAY_RATE = 0,

	LR= 6e-5,
	EPOCHS = 2
)