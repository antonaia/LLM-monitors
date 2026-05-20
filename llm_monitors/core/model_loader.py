"""
Carga abstracta de modelos. Soporta cualquier modelo de Hugging Face
compatible con AutoModelForCausalLM.
"""

import torch
from typing import Optional, Tuple
from transformers import AutoModelForCausalLM, AutoTokenizer


class ModelLoader:
    """
    Carga modelos para uso con los monitores.
    
    Importante: por defecto usa attn_implementation="eager" porque los
    Monitores 1 (Attention) y 2 (Confidence) necesitan acceder a los
    pesos de atención y a los logits crudos. Si solo usás monitores
    3, 4, 5, podés usar attn_implementation="sdpa" para mejor performance.
    """
    
    # Modelos conocidos y testeados. Podés usar cualquier otro string de HF.
    KNOWN_MODELS = {
        "gemma-2b": "google/gemma-2-2b-it",
        "gemma-9b": "google/gemma-2-9b-it",
        "gemma-27b": "google/gemma-2-27b-it",
        "llama-3-8b": "meta-llama/Llama-3.1-8B-Instruct",
        "qwen-2.5-7b": "Qwen/Qwen2.5-7B-Instruct",
        "mistral-7b": "mistralai/Mistral-7B-Instruct-v0.3",
    }
    
    @classmethod
    def load(
        cls,
        model_name: str,
        device: Optional[str] = None,
        dtype: str = "bf16",
        attn_implementation: str = "eager",
    ) -> Tuple[AutoModelForCausalLM, AutoTokenizer]:
        """
        Carga un modelo y su tokenizer.
        
        Args:
            model_name: string del modelo. Puede ser un alias conocido
                (ej. "gemma-2b") o un repo HF (ej. "google/gemma-2-9b-it").
            device: "cuda" o "cpu". Si None, detecta automáticamente.
            dtype: "bf16" (default, recomendado), "fp16" o "fp32".
            attn_implementation: "eager" (necesario para Monitores 1 y 2)
                o "sdpa" (más rápido pero sin acceso a attention weights).
        
        Returns:
            (model, tokenizer) listos para usar.
        """
        # Resolver alias
        repo_id = cls.KNOWN_MODELS.get(model_name, model_name)
        
        # Detectar device
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Dtype
        dtype_map = {
            "bf16": torch.bfloat16,
            "fp16": torch.float16,
            "fp32": torch.float32,
        }
        torch_dtype = dtype_map.get(dtype, torch.bfloat16)
        
        print(f"[ModelLoader] Cargando {repo_id} ({dtype}, attn={attn_implementation})...")
        
        tokenizer = AutoTokenizer.from_pretrained(repo_id)
        
        model = AutoModelForCausalLM.from_pretrained(
            repo_id,
            torch_dtype=torch_dtype,
            device_map=device,
            attn_implementation=attn_implementation,
        )
        model.eval()
        
        n_params = sum(p.numel() for p in model.parameters())
        print(f"[ModelLoader] Listo: {n_params/1e9:.2f}B parámetros, "
              f"{model.config.num_hidden_layers} capas, device={device}")
        
        return model, tokenizer
    
    @classmethod
    def list_known(cls) -> dict:
        """Lista de modelos con alias predefinido."""
        return dict(cls.KNOWN_MODELS)
