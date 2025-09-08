import json
import os
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Sequence, Union

from transformers.tokenization_utils import AddedToken, PreTrainedTokenizer

class DNABaseTokenizer(PreTrainedTokenizer):
    
    def __init__(
            self,
            vocab_file,
            add_prefix_space=False,
            **kwargs
    ):
        """
        DNA Base {A, C, G, T} tokenizer

        Args:
            chars: List of nucleotide characters. 
        """
    
        bos_token = AddedToken("[BOS]", lstrip=False, rstrip=False)
        eos_token = AddedToken("[EOS]", lstrip=False, rstrip=False)
        unk_token = AddedToken("[UNK]", lstrip=False, rstrip=False)
        pad_token = AddedToken("[PAD]", lstrip=False, rstrip=False)
        
        # other special tokens. might not be used.
        # sep_token = AddedToken("[SEP]", lstrip=False, rstrip=False)
        # cls_token = AddedToken("[CLS]", lstrip=False, rstrip=False)
        # mask_token = AddedToken("[MASK]", lstrip=True, rstrip=False)
        with open(vocab_file, encoding="utf-8") as vocab_handle:
            self.encoder = json.load(vocab_handle)
        self.decoder = {v: k for k, v in self.encoder.items()}

        super().__init__(
            bos_token=bos_token,
            eos_token=eos_token,
            unk_token=unk_token,
            pad_token=pad_token,
            add_prefix_space=add_prefix_space,
            **kwargs
        )

        # save args for save_pretrained method
        self.cfg = {
            "vocab_file": vocab_file,
            "add_prefix_space": add_prefix_space
        }

    @property
    def vocab_size(self) -> int:
        return len(self.encoder)
    
    def get_vocab(self):
        return dict(self.encoder, **self.added_tokens_encoder)
    
    def _tokenize(self, text):
        return list(text)
    
    def _convert_token_to_id(self, token):
        return self.encoder.get(token, self.unk_token)
    
    def _convert_id_to_token(self, index):
        return self.decoder[index]
    
    def convert_tokens_to_string(self, tokens):
        return "".join(tokens)
    
    def build_inputs_with_special_tokens(self, token_ids_0, token_ids_1=None):
        bos_token_id = [self.bos_token_id]
        eos_token_id = [self.eos_token_id]

        output = bos_token_id + token_ids_0 + eos_token_id

        if token_ids_1 is None:
            return output
        
        return output + bos_token_id + token_ids_1 + eos_token_id
    
    def get_special_tokens_mask(
            self, token_ids_0: List[int], token_ids_1: Optional[List[int]], already_has_special_tokens: bool = False
        ) -> List[int]:
        """
        Retrieves sequence ids from a token list that has no special tokens added. This method is called when adding
        special tokens using the tokenizer `prepare_for_model` or `encode_plus` methods.

        Args:
            token_ids_0 (`List[int]`):
                List of IDs.
            token_ids_1 (`List[int]`, *optional*):
                Optional second list of IDs for sequence pairs.
            already_has_special_tokens (`bool`, *optional*, defaults to `False`):
                Whether or not the token list is already formatted with special tokens for the model.

        Returns:
            `List[int]`: A list of integers in the range [0, 1]: 1 for a special token, 0 for a sequence token.
        """

        if already_has_special_tokens:
            return super().get_special_tokens_mask(
                token_ids_0=token_ids_0, token_ids_1=token_ids_1, already_has_special_tokens=True
            )

        mask = [1] + ([0] * len(token_ids_0)) + [1]
        if token_ids_1 is None:
            return mask

        return mask + [1] + ([0] * len(token_ids_1)) + [1]
    
    def create_token_type_ids_from_sequences(
            self, token_ids_0: List[int], token_ids_1: Optional[List[int]] = None, 
    ) -> List[int]:
        bos_token_id = [self.bos_token_id]
        eos_token_id = [self.eos_token_id]

        output = bos_token_id + token_ids_0 + eos_token_id
        if token_ids_1 is None:
            return len(output) * [0]
        
        return len(output) * [0] + len(bos_token_id + token_ids_1 + eos_token_id) * [1]
    
    def save_vocabulary(self, save_directory: str, filename_prefix: Optional[str] = None) -> Tuple[str]:
        vocab_file = os.path.join(
            save_directory, (filename_prefix + "-" if filename_prefix else "") + "vocab.json"
        )
        merge_file = os.path.join(
            save_directory, (filename_prefix + "-" if filename_prefix else "") + "merge.json"
        )
        with open(vocab_file, "w", encoding="utf-8") as f:
            f.write(json.dumps(self.encoder, indent=2, sort_keys=False, ensure_ascii=False) + "\n")
        with open(merge_file, "w", encoding="utf-8") as g:
            g.write(json.dumps(self.get_vocab(), indent=2, sort_keys=False, ensure_ascii=False) + "\n")

        return (vocab_file, merge_file)
    
    # simply save vocab_file and cfgs to instantiate Tokenizer.
    # should consider parameterizing special tokens: TODO
    def save_pretrained(self, save_directory: Union[str, os.PathLike], **kwargs):

        if os.path.isfile(save_directory):
            raise ValueError(f"Provided path ({save_directory}) should be a directory, not a file")

        os.makedirs(save_directory, exist_ok=True)

        self.save_vocabulary(save_directory=save_directory)

        tokenizer_cfg_file = os.path.join(save_directory, "tokenizer_config.json")
        with open(tokenizer_cfg_file, "w", encoding="utf-8") as config_handle:
            config_handle.write(json.dumps(self.cfg, indent=2) + "\n")

        return tokenizer_cfg_file
    
    @classmethod
    def from_pretrained(cls, save_directory: Union[str, os.PathLike], **kwargs):
        tokenizer_cfg_file = os.path.join(save_directory, "tokenizer_config.json")
        with open(tokenizer_cfg_file, encoding="utf-8") as cfg_handle:
            cfg = json.load(cfg_handle)
        
        return cls(**cfg)
