from agentflow.judge import judge_numeric


def test_decimal_fraction_and_formatting():
    assert judge_numeric('', '0.5', '0.5') == (True, 'numeric_match')
    assert judge_numeric('', '0.5', '1/2') == (True, 'numeric_match')
    assert judge_numeric('', '0.5', 'The answer is 0.50 (rounded to 2 decimals)') == (True, 'numeric_match')
    assert judge_numeric('', '1200', 'The answer is $1,200') == (True, 'numeric_match')
    assert judge_numeric('', '-1.5', 'Final answer: −1.5') == (True, 'numeric_match')
    assert judge_numeric('', '46.17', 'so the speed is $46.17 km/h') == (True, 'numeric_match')


def test_ambiguous_and_refusals_do_not_become_correct():
    assert judge_numeric('', '0.5', 'I cannot calculate it; input includes 0.5') == (False, 'unparseable')
    assert judge_numeric('', '10', 'I do not know the answer, but input is 10') == (False, 'unparseable')
    assert judge_numeric('', '2', 'The inputs are 1 and 2') == (False, 'unparseable')
    assert judge_numeric('', '0.5', '1/0') == (False, 'unparseable')
    assert judge_numeric('', '3', '') == (False, 'empty')
    assert judge_numeric('', '3', 'no idea') == (False, 'unparseable')
    assert judge_numeric('', '46.17', '46.2') == (False, 'numeric_mismatch')


def test_observed_validation_outputs():
    assert judge_numeric('', '24.75', '25% of 99 is 24.75 when rounded to 2 decimal places.')[0]
    assert judge_numeric('', '12', 'The calculation was 200 times 0.06 = 12. Therefore, the total interest earned is $12.00.')[0]
    assert judge_numeric('', '155', 'The area is 155.00 square meters. This was calculated by multiplying 31 by 5, resulting in 155 square meters.')[0]


def test_observed_story_outputs():
    assert judge_numeric('', '6903', '6953 + 1047 - 1097 = 6903')[0]
    assert judge_numeric('', '10866', 'There are 6424 + 1748 + 2694 = 10866. Therefore, Iris has 10866 pastries.')[0]
    assert judge_numeric('', '2760', 'She cannot have negative apples. Therefore, Grace has 1356 trucks + 1404 balls = 2760 toys.')[0]
    assert judge_numeric('', '8289', 'Sam has 7041 pants and 1248 hats, totaling 8289 clothes.')[0]
    assert judge_numeric('', '4355', 'Therefore, Quinn has a total of 4355 cars + 162 pencils = 4517 toys.')[0] is False
