from app.matcher import MatchRequest, match_resume_to_jd


def test_tfidf_similarity_higher_for_related_texts():
    resume = b"Python developer with Flask, SQL, and machine learning. Built NLP pipelines."
    jd = b"We need a Python engineer with Flask and NLP experience. SQL is a plus."

    req = MatchRequest(
        resume_filename="r.txt",
        resume_content=resume,
        jd_filename="j.txt",
        jd_content=jd,
        mode="tfidf",
    )

    result = match_resume_to_jd(req)
    assert result.error is None
    assert 0.05 <= result.similarity <= 1.0
    assert isinstance(result.missing_skills, list)


def test_handles_empty_extraction():
    req = MatchRequest(
        resume_filename="r.txt",
        resume_content=b" ",
        jd_filename="j.txt",
        jd_content=b"some job",
        mode="tfidf",
    )
    result = match_resume_to_jd(req)
    assert result.error is not None
