"""quickstart.py — distill a frontier model into a task-specific SLM, start to finish."""
from app.sdk import Distiller

d = Distiller(
    teacher="teacher outputs in paired_chat.json",  # provenance label for this paired dataset
    student="Qwen/Qwen2.5-1.5B-Instruct",      # compact Apache-2.0 example student
    task="customer_support",
)

d.add_json("examples/paired_chat.json")        # upload once...
d.add_chat_sessions()                          # ...or pull in everything collected via chat

d.train(mode="sft")                            # LoRA fine-tune (mode="kd" for logit distillation)
d.evaluate()                                   # blocks export if the student looks degenerate

paths = d.export(formats=["gguf:Q4_K_M", "gguf:Q8_0"])
print("Your model is ready:", paths)

router = d.as_router(similarity_threshold=0.12)  # student handles routine traffic,
                                                   # falls back to the teacher automatically
print("Router calibrated against", router.corpus_size, "training prompts")
