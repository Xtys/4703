import os
import json
import torch
import re
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm

RETRIEVERS = ["output/rankerE.json", "output/rankerF.json"]
LLM_NAMES = [
    "mistralai/Mistral-7B-Instruct-v0.3",
]

OUTPUT_BASE = "output/rag_run_{retr}_{llm}.json"

TOP_K_CONTEXT = 3
MAX_TOKENS = 128


def load_llm(llm_name):
    tokenizer = AutoTokenizer.from_pretrained(llm_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        llm_name, torch_dtype=torch.float16, device_map="auto"
    )
    return tokenizer, model


def clean_flags(text):
    if not isinstance(text, str):
        return text
    text = re.sub(r"<\|/?(im_start|im_end|user|assistant|system)\|?>", "", text)
    text = re.sub(r"<start_of_turn>|<end_of_turn>", "", text)
    text = re.sub(r"\[/?INST\]", "", text)
    text = re.sub(r"<s>|</s>", "", text)
    text = re.sub(r"<\|/?(prompter)\|?>", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def generate_answer(tokenizer, model, prompt):
    device = model.device
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            messages = [{"role": "user", "content": prompt}]
            input_ids = tokenizer.apply_chat_template(messages, return_tensors="pt").to(
                device
            )
            attention_mask = torch.ones_like(input_ids)  # ensure attention mask exists
        except ValueError:
            # Fallback
            input_data = tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=2048,
                padding=True,
            ).to(device)
            input_ids = input_data["input_ids"]
            attention_mask = input_data["attention_mask"]
    else:
        input_data = tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=2048,
            padding=True,
        ).to(device)
        input_ids = input_data["input_ids"]
        attention_mask = input_data["attention_mask"]

    with torch.no_grad():
        outputs = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=MAX_TOKENS,
            temperature=0.7,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
        )

    text = tokenizer.decode(
        outputs[0][input_ids.shape[1] :],
        skip_special_tokens=True,
        max_length=512,
    )
    return clean_flags(text)


def main():
    queries = json.load(open("data/rag.json", "r"))
    for llm_name in LLM_NAMES:
        print(f"Loading LLM: {llm_name}")
        tokenizer, model = load_llm(llm_name)

        for retr_path in RETRIEVERS:
            retr_data = json.load(open(retr_path, "r"))
            retr_dict = {d["query"]: d["retrieval_list"] for d in retr_data}

            out_path = OUTPUT_BASE.format(
                retr=retr_path.split("/")[-1][:-5], llm=llm_name.split("/")[-1]
            )

            # Skip if already done
            if os.path.exists(out_path):
                print(
                    f"Skipping {retr_path.split('/')[-1]} + {llm_name} (already completed)"
                )
                continue

            print(f"Running {retr_path.split('/')[-1]} + {llm_name}")

            results = []
            for q in tqdm(queries, desc="RAG Gen"):
                if q["question_type"] == "null_query":
                    continue

                retrieval = retr_dict.get(q["query"], [])
                context = " ".join([r["text"][:300] for r in retrieval[:TOP_K_CONTEXT]])
                prompt = f"Context: {context}\n\nQuery: {q['query']}\n\nAnswer from context only, concisely:"
                pred = generate_answer(tokenizer, model, prompt)
                results.append(
                    {
                        "query": q["query"],
                        "prompt": prompt,
                        "model_answer": pred,
                        "gold_answer": q["answer"],
                        "question_type": q["question_type"],
                    }
                )

            json.dump(results, open(out_path, "w"), indent=2)
            print(f"Saved {out_path}")

        cache_model_name = llm_name.replace("/", "--")
        cache_dir = f"/home/comp4703/.cache/huggingface/hub/models--{cache_model_name}"
        if os.path.exists(cache_dir):
            os.system(f"rm -rf {cache_dir}")
            print(f"Cache cleared for {llm_name}")
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
