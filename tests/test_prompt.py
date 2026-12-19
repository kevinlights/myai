from myai.prompt import build_system_prompt, load_agents_md


def test_prompt_without_agents_md(tmp_path):
    prompt = build_system_prompt(tmp_path)
    assert str(tmp_path) in prompt
    assert "bash" in prompt
    assert "AGENTS.md" not in prompt


def test_prompt_includes_agents_md(tmp_path):
    (tmp_path / "AGENTS.md").write_text("# 项目规则\n- 始终用中文回复\n", encoding="utf-8")
    assert load_agents_md(tmp_path) == "# 项目规则\n- 始终用中文回复"
    prompt = build_system_prompt(tmp_path)
    assert "# 项目规则\n- 始终用中文回复" in prompt
    assert "AGENTS.md" in prompt
    assert str(tmp_path) in prompt


def test_blank_agents_md_is_ignored(tmp_path):
    (tmp_path / "AGENTS.md").write_text("   \n", encoding="utf-8")
    assert load_agents_md(tmp_path) == ""
    assert "AGENTS.md" not in build_system_prompt(tmp_path)
