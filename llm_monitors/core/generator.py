"""
Generador token-por-token con hooks para los monitores.

Cada monitor declara qué señales necesita (attentions, hidden_states, internals).
El generador habilita en el forward pass SOLO lo que algún monitor activo pidió.
Eso minimiza el costo: si no hay monitor de atención activo, no se computan
attention weights, que son caros.
"""

import torch
from typing import Any, Dict, List

from .types import MonitorPhase


class HookedGenerator:
    """
    Genera token por token, llamando hooks de monitores.
    
    Optimización: solo habilita output_attentions y output_hidden_states
    si algún monitor activo los necesita.
    """
    
    def __init__(self, model, tokenizer, device, monitors: List = None):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.monitors = monitors or []
        
        self.during_monitors = [
            m for m in self.monitors
            if m.phase == MonitorPhase.DURING_GENERATION and m.is_available
        ]
        
        # Detectar qué señales pedir al modelo
        self.needs_attentions = any(
            getattr(m, "requires_attentions", False) for m in self.during_monitors
        )
        self.needs_hidden_states = any(
            getattr(m, "requires_hidden_states", False) for m in self.during_monitors
        )
    
    def generate(
        self,
        prompt: str,
        max_tokens: int = 200,
        do_sample: bool = False,
        temperature: float = 1.0,
    ) -> Dict[str, Any]:
        messages = [{"role": "user", "content": prompt}]
        inputs = self.tokenizer.apply_chat_template(
            messages, return_tensors="pt",
            add_generation_prompt=True, return_dict=True,
        ).to(self.device)
        input_ids = inputs["input_ids"]
        instr_len = input_ids.shape[1]
        
        init_context = {
            "model": self.model,
            "tokenizer": self.tokenizer,
            "prompt": prompt,
            "device": self.device,
            "instr_len": instr_len,
        }
        for m in self.during_monitors:
            m.initialize(init_context)
        
        generated = input_ids.clone()
        token_ids: List[int] = []
        
        for step in range(max_tokens):
            # FASE A: forward pass
            with torch.no_grad():
                out = self.model(
                    generated,
                    output_attentions=self.needs_attentions,
                    output_hidden_states=self.needs_hidden_states,
                )
            
            logits = out.logits[0, -1, :].clone()
            attentions = out.attentions if self.needs_attentions else None
            hidden_states = out.hidden_states if self.needs_hidden_states else None
            
            context = {
                "step": step,
                "logits": logits,  # mutable — monitores pueden modificarlo en pre_sample
                "attentions": attentions,
                "hidden_states": hidden_states,
                "instr_len": instr_len,
                "model": self.model,
                "tokenizer": self.tokenizer,
                "device": self.device,
            }
            
            # FASE B: pre_sample — monitores pueden modificar logits
            for m in self.during_monitors:
                m.pre_sample(context)
            
            # FASE C: sampling (con logits posiblemente modificados)
            if do_sample:
                probs = torch.softmax(logits / max(0.01, temperature), dim=-1)
                next_token_id = int(torch.multinomial(probs, num_samples=1).item())
            else:
                next_token_id = int(logits.argmax().item())
            
            token_text = self.tokenizer.decode([next_token_id])
            context["token_id"] = next_token_id
            context["token_text"] = token_text
            
            # FASE D: update — monitores registran el token elegido
            for m in self.during_monitors:
                m.update(context)
            
            token_ids.append(next_token_id)
            generated = torch.cat(
                [generated, torch.tensor([[next_token_id]], device=self.device)],
                dim=1
            )
            
            if next_token_id == self.tokenizer.eos_token_id:
                break
        
        text = self.tokenizer.decode(generated[0, instr_len:], skip_special_tokens=True)
        
        return {
            "text": text,
            "n_tokens": len(token_ids),
            "instr_len": instr_len,
            "token_ids": token_ids,
        }
