from secsa.core.state import estimate_mastery


def test_positive_mastery_increases_with_accuracy_and_support():
    low = estimate_mastery(0.2, 100, prior_focus="positive")
    high = estimate_mastery(0.8, 100, prior_focus="positive")
    uncertain = estimate_mastery(0.8, 0, prior_focus="positive")

    assert high.mastery > low.mastery
    assert uncertain.mastery == 0.5
    assert high.prior_strength == high.success_prior
    assert high.mastery_semantics == "competence"


def test_negative_mastery_means_misconception_resistance():
    vulnerable = estimate_mastery(0.2, 100, prior_focus="negative")
    resistant = estimate_mastery(0.8, 100, prior_focus="negative")

    assert resistant.mastery > vulnerable.mastery
    assert vulnerable.misconception_prior > resistant.misconception_prior
    assert vulnerable.prior_strength == vulnerable.misconception_prior
    assert vulnerable.mastery_semantics == "misconception_resistance"

