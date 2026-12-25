from classifier import classify_by_keywords, clean, load_data, predict, train
from replies import REPLIES


def test_clean_joins_spellings():
    assert clean("أُريد كلمة") == clean("اريد كلمه")


def test_keywords():
    assert classify_by_keywords("نسيت كلمة المرور") == "تسجيل الدخول"
    assert classify_by_keywords("مرحبا") == "استفسار عام"


def test_data_is_balanced_and_unique():
    data = load_data()
    assert not data["text"].duplicated().any()
    assert data["label"].value_counts().nunique() == 1


def test_model_and_replies():
    data = load_data()
    label, confidence = predict(train(data), "أبي أجدد عقد العمل")
    assert label == "العقود"
    assert 0 <= confidence <= 1
    assert set(REPLIES) == set(data["label"])
