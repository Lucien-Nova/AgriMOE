from scripts.native_dense_joint_pilot_gpu5 import OUTPUT_INSTRUCTION, prompt_for


def test_train_and_inference_contract_allows_source_answer_details():
    row = {"question": "Is this leaf healthy or diseased?", "answer_mode": "short"}
    prompt = prompt_for(row)
    assert prompt.user == row["question"] + "\n" + OUTPUT_INSTRUCTION
    assert "shortest correct phrase" not in prompt.user
    assert prompt.max_new_tokens == 96 and prompt.answer_mode == "short"
    generation = prompt_for({"question": "Describe the symptoms.", "answer_mode": "generation"})
    assert generation.system == prompt.system and generation.max_new_tokens == 96
