import math
import os # To get the width of the terminal
from tqdm import tqdm

from datasets import Dataset

def BuildDataset(RawData, Tokenizer):
	Formatted = []

	ProgressBar = tqdm(total = len(RawData), desc="  ", unit = " samples", colour = "#b5a3c2")

	for Sample in RawData:
		ProgressBar.update(1)
		Formatted.append({
			"text": 
			Tokenizer.apply_chat_template(
				Sample,
				tokenize=False,
				add_generation_prompt=False
			)
		})

		import random
	
	ProgressBar.close()

	random.shuffle(Formatted)
	
	# TODO - Make dataset builder save to cache, pretty printing

	return Dataset.from_list(Formatted)


def PrintDatasetStats(Dataset, Columns = 25, Rows = 20):
	TerminalWidth = os.get_terminal_size().columns
	Columns = min(Columns, TerminalWidth//3)
	
	# Simple stats
	Max = 0
	Total = 0
	for Sample in Dataset["text"]:
		Length = len(Sample)
		
		Max = max(Max, Length)
		Total += Length
	
	Average = Total / len(Dataset)


	print(f"Samples: {len(Dataset)}")
	print(f"Dataset average tokens: {Average:.1f}")
	print(f"Dataset max length: {Max}")
	print(f"Total dataset tokens {Total}")
	
	# TODO - FINISH LATER


