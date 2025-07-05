"""
Tests for tensor_memory.auto_tagger — keyword extraction and lambda-intent detection.
"""

import pytest

from tensor_memory.auto_tagger import extract_tags, detect_lambda_intent


class TestExtractTags:
    def test_extract_tags_basic(self):
        """Basic tag extraction should pick up key terms from the text."""
        tags = extract_tags("Python is a great programming language for data science")
        assert "python" in tags
        assert "programming" in tags

    def test_extract_tags_removes_stopwords(self):
        """Common stopwords should be filtered out of extracted tags."""
        tags = extract_tags("the quick brown fox jumps over the lazy dog and is very fast")
        # "the", "over", "and", "is", "very" are all stopwords
        for stopword in ("the", "over", "and", "is", "very"):
            assert stopword not in tags

    def test_extract_tags_max_limit(self):
        """max_tags parameter should cap the number of returned tags."""
        text = (
            "Python JavaScript TypeScript Rust Golang Java Ruby "
            "Docker Kubernetes Linux Redis PostgreSQL MongoDB"
        )
        tags = extract_tags(text, max_tags=3)
        assert len(tags) == 3

    def test_extract_tags_empty_input(self):
        """Empty string should return an empty list."""
        tags = extract_tags("")
        assert tags == []


class TestDetectLambdaIntent:
    def test_detect_lambda_remember(self):
        """'Remember that ...' should trigger with the rule text captured."""
        result = detect_lambda_intent("Remember that I prefer dark mode")
        assert result is not None
        assert "dark mode" in result["rule_text"]
        assert result["trigger"] == "remember_that"

    def test_detect_lambda_always(self):
        """'Always ...' with a non-casual verb should trigger with boost 0.20."""
        result = detect_lambda_intent("Always use Python for scripts")
        assert result is not None
        assert result["boost"] == 0.20
        assert result["trigger"] == "always"

    def test_detect_lambda_never(self):
        """'Never ...' with a non-casual verb should trigger with boost 0.20."""
        result = detect_lambda_intent("Never use tabs for indentation")
        assert result is not None
        assert result["boost"] == 0.20
        assert result["trigger"] == "never"

    def test_detect_lambda_prefer(self):
        """'I prefer ...' should trigger with boost 0.10."""
        result = detect_lambda_intent("I prefer concise answers")
        assert result is not None
        assert result["boost"] == 0.10
        assert result["trigger"] == "i_prefer"

    def test_detect_lambda_my_name(self):
        """'My name is ...' should detect as a lambda intent."""
        result = detect_lambda_intent("My name is Jay")
        assert result is not None
        assert result["trigger"] == "my_name_is"
        assert "Jay" in result["rule_text"]

    def test_detect_lambda_negative(self):
        """Casual statements with 'always' + casual verb should return None."""
        result = detect_lambda_intent("I always eat breakfast")
        assert result is None

    def test_detect_lambda_negative_normal(self):
        """Normal questions should not trigger lambda detection."""
        result = detect_lambda_intent("What is machine learning?")
        assert result is None

    def test_detect_lambda_case_insensitive(self):
        """Pattern matching should be case-insensitive."""
        result = detect_lambda_intent("REMEMBER THAT I like Python")
        assert result is not None
        assert result["trigger"] == "remember_that"
