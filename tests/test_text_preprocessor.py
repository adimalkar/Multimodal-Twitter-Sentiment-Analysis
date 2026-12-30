import math

import pytest

from src.text_preprocessor import TweetPreprocessor


class TestUnicodeAndHtmlNormalization:
    def test_unescapes_html_entities(self):
        pp = TweetPreprocessor()
        assert pp.clean_text("Cats &amp; Dogs &lt;3") == "cats & dogs love"

    def test_removes_zero_width_and_normalizes_whitespace(self):
        pp = TweetPreprocessor()
        raw = "Hello\u200b\ufeff\xa0world\n\t  today!"
        assert pp.clean_text(raw) == "hello world today!"

    def test_normalizes_curly_apostrophes_before_contraction_expansion(self):
        pp = TweetPreprocessor()
        assert pp.clean_text("I\u2019m sure he didn\u2019t go") == "i am sure he did not go"

    @pytest.mark.parametrize("bad_input", [None, 123, 4.5, float("nan"), [], {}])
    def test_non_string_returns_empty_string(self, bad_input):
        pp = TweetPreprocessor()
        assert pp.clean_text(bad_input) == ""


class TestUrlsMentionsAndRetweets:
    def test_strips_http_https_and_www_case_insensitively(self):
        pp = TweetPreprocessor()
        raw = "Visit HTTPS://Example.COM/path and www.test.org/page!"
        assert pp.clean_text(raw) == "visit and !"

    def test_url_token_replacement_preserves_custom_token_casing(self):
        pp = TweetPreprocessor(url_token="<URL>", lowercase=True)
        raw = "Check https://t.co/xyz123!"
        assert pp.clean_text(raw) == "check <URL> !"

    def test_strips_mentions_and_preserves_email_addresses(self):
        pp = TweetPreprocessor()
        raw = "Hey @alice_123 email support@example.com please"
        assert pp.clean_text(raw) == "hey email support@example.com please"

    def test_mention_token_replacement(self):
        pp = TweetPreprocessor(mention_token="<USER>")
        assert pp.clean_text("Thanks @bob!") == "thanks <USER> !"

    def test_strips_rt_prefix_and_leading_colon(self):
        pp = TweetPreprocessor()
        assert pp.clean_text("RT @alice: I love this!") == "i love this!"
        assert pp.clean_text("rt @bob: amazing") == "amazing"

    def test_rt_prefix_with_mention_token(self):
        pp = TweetPreprocessor(mention_token="<USER>")
        assert pp.clean_text("RT @alice: Great work") == "<USER> great work"

    def test_strip_rt_disabled_keeps_rt(self):
        pp = TweetPreprocessor(strip_rt=False)
        assert pp.clean_text("RT @alice: Great work") == "rt : great work"

    def test_wrapped_and_balanced_parenthesized_urls(self):
        pp = TweetPreprocessor(url_token="<URL>")
        assert pp.clean_text("See (https://t.co/abc) now") == "see ( <URL> ) now"
        assert pp.clean_text("See [https://t.co/abc] now") == "see [ <URL> ] now"
        assert pp.clean_text("See <https://t.co/abc> now") == "see < <URL> > now"
        assert (
            pp.clean_text(
                "See (https://en.wikipedia.org/wiki/Python_(programming_language))."
            )
            == "see ( <URL> )."
        )

    def test_url_pattern_respects_word_dot_and_at_boundaries(self):
        pp = TweetPreprocessor(normalize_elongation=False)
        assert pp.clean_text("awww.so cute!") == "awww.so cute!"
        assert pp.clean_text("awww.omg.com") == "awww.omg.com"
        assert (
            pp.clean_text("Email me@www.example.com today")
            == "email me@www.example.com today"
        )
        assert pp.clean_text("sub.www.example.com") == "sub.www.example.com"
        assert pp.clean_text("visithttps://t.co/abc") == "visithttps://t.co/abc"
        assert pp.clean_text("link:https://t.co/abc") == "link:"
        assert pp.clean_text("link:www.test.org/a") == "link:"
        assert pp.clean_text("I typed www. by mistake") == "i typed www. by mistake"

    def test_url_pattern_rejects_bare_prefixes_with_punctuation_or_emojis(self):
        pp = TweetPreprocessor(url_token="<URL>", normalize_elongation=False)
        for text, expected in (
            ("I typed www.. today", "i typed www.. today"),
            ("I typed www., right?", "i typed www., right?"),
            ("I typed www.!", "i typed www.!"),
            ("I typed www.?", "i typed www.?"),
            ("I typed www... wait", "i typed www... wait"),
            ("Check https://! wow", "check https://! wow"),
            ("Check http://. wow", "check http://. wow"),
            ("Check www.🔥", "check www. fire"),
            ("Check https://🔥", "check https:// fire"),
        ):
            assert pp.clean_text(text) == expected

    def test_url_pattern_does_not_swallow_glued_emojis_and_keeps_ipv6(self):
        pp = TweetPreprocessor(url_token="<URL>")
        assert pp.clean_text("Check https://example.com🔥") == "check <URL> fire"
        assert pp.clean_text("Check https://example.com🔥!") == "check <URL> fire !"
        assert pp.clean_text("Check https://example.com🔥wow") == (
            "check <URL> fire wow"
        )
        assert pp.clean_text("Local http://[::1]:8080/api") == "local <URL>"
        assert pp.clean_text("IDN https://münchen.de/test") == "idn <URL>"

    def test_url_pattern_preserves_guillemets_and_unicode_ellipsis(self):
        pp = TweetPreprocessor(url_token="<URL>")
        assert pp.clean_text("See «https://t.co/abc» now") == "see « <URL> » now"
        assert pp.clean_text("See «https://t.co/abc», now") == "see « <URL> », now"
        assert pp.clean_text("See https://t.co/abc… now") == "see <URL> … now"
        assert pp.clean_text("See https://t.co/abc…! now") == "see <URL> …! now"
        assert pp.clean_text("Check http://… wow") == "check http://… wow"
        assert pp.clean_text("Check www.… wow") == "check www.… wow"


class TestHashtagHandling:
    def test_splits_camelcase_acronyms_underscores_and_digits(self):
        pp = TweetPreprocessor()
        assert pp.clean_text("#BestDayEver") == "best day ever"
        assert pp.clean_text("#USAToday") == "usa today"
        assert pp.clean_text("#COVID19Update") == "covid 19 update"
        assert pp.clean_text("#not_happy_today") == "not happy today"
        assert pp.clean_text("#iLovePython") == "i love python"

    def test_split_hashtags_false_keeps_compound_word(self):
        pp = TweetPreprocessor(split_hashtags=False)
        assert pp.clean_text("#BestDayEver") == "bestdayever"

    def test_preserve_hashtags_false_removes_hashtags(self):
        pp = TweetPreprocessor(preserve_hashtags=False)
        assert pp.clean_text("So excited #BestDayEver") == "so excited"


class TestEmoticonsAndEmojis:
    def test_normalizes_ascii_emoticons(self):
        pp = TweetPreprocessor()
        assert pp.clean_text("Great news :) <3") == "great news smile love"
        assert pp.clean_text("So disappointed :( </3") == "so disappointed sad heartbreak"
        assert pp.clean_text("No way :O") == "no way surprised"

    def test_emoticons_do_not_match_times_or_paths(self):
        pp = TweetPreprocessor()
        assert pp.clean_text("Meeting at 10:30 on C:/docs") == "meeting at 10:30 on c:/docs"

    def test_normalizes_unicode_emojis_with_spacing(self):
        pp = TweetPreprocessor()
        assert pp.clean_text("Love this😍😍🔥") == "love this love love fire"
        assert pp.clean_text("Terrible service 😡👎") == "terrible service angry thumbs down"

    def test_disable_emoticon_and_emoji_normalization(self):
        pp = TweetPreprocessor(normalize_emoticons=False, normalize_emojis=False)
        assert pp.clean_text("Happy :) 😍") == "happy :) 😍"

    def test_emojis_with_skin_tone_modifiers_do_not_leave_orphan_modifiers(self):
        pp = TweetPreprocessor()
        assert pp.clean_text("Great job 👍🏻👏🏽") == "great job thumbs up applause"

    def test_emoticons_wrapped_in_delimiters_or_glued_to_emojis(self):
        pp = TweetPreprocessor()
        assert pp.clean_text('I feel ":)" today') == 'i feel " smile " today'
        assert pp.clean_text("I feel ':)' today") == "i feel ' smile ' today"
        assert pp.clean_text("Not bad (:D) really") == "not bad ( laugh ) really"
        assert pp.clean_text("Good [:)]") == "good [ smile ]"
        assert pp.clean_text("Great :)🔥") == "great smile fire"
        assert pp.clean_text("Great 😊:D") == "great happy laugh"
        assert pp.clean_text("love <3🔥") == "love love fire"
        assert pp.clean_text('He said "great :)!"') == 'he said "great smile !"'
        assert pp.clean_text("foo:p bar") == "foo:p bar"


class TestElongationContractionsAndSlang:
    def test_normalizes_elongated_characters_preserving_valid_doubles(self):
        pp = TweetPreprocessor()
        assert pp.clean_text("sooooo goooood happpy") == "soo good happy"
        assert pp.clean_text("NOooo way") == "noo way"
        assert pp.clean_text("SoOoOoO good") == "soo good"
        pp_cased = TweetPreprocessor(lowercase=False)
        assert pp_cased.clean_text("NOooo way") == "NOO way"

    def test_disable_elongation_normalization(self):
        pp = TweetPreprocessor(normalize_elongation=False)
        assert pp.clean_text("sooooo") == "sooooo"

    def test_elongation_preserves_bare_www_prefix_only(self):
        pp = TweetPreprocessor()
        assert pp.clean_text("I typed www. by mistake") == "i typed www. by mistake"
        assert pp.clean_text("I typed www.!") == "i typed www.!"
        assert pp.clean_text("Go to www.. now") == "go to www.. now"
        assert pp.clean_text("Check www.🔥") == "check www. fire"
        assert pp.clean_text("Check wwww.") == "check ww."
        assert pp.clean_text("awww. so cute!") == "aww. so cute!"
        pp_cased = TweetPreprocessor(lowercase=False)
        assert (
            pp_cased.clean_text("I typed WWW. by mistake") == "I typed WWW. by mistake"
        )

    def test_expands_contractions_and_preserves_case_when_not_lowercased(self):
        pp = TweetPreprocessor(lowercase=False)
        assert pp.clean_text("I'm sure Don't CAN'T") == "I am sure Do not CANNOT"

    def test_normalizes_twitter_slang(self):
        pp = TweetPreprocessor()
        assert pp.clean_text("tbh idk why u did that smh") == (
            "to be honest i do not know why you did that shaking my head"
        )
        assert pp.clean_text("coffee w/o sugar pls") == "coffee without sugar please"

    def test_disable_slang_normalization(self):
        pp = TweetPreprocessor(normalize_slang=False)
        assert pp.clean_text("tbh idk") == "tbh idk"

    def test_slang_does_not_corrupt_dotted_acronyms_or_hyphenated_compounds(self):
        pp = TweetPreprocessor()
        assert (
            pp.clean_text("The U.S. economy and U-turn in E.U.")
            == "the u.s. economy and u-turn in e.u."
        )
        assert pp.clean_text("miss u... how are u?") == "miss you... how are you?"


class TestNegationScoping:
    def test_marks_negation_scope_until_clause_boundary(self):
        pp = TweetPreprocessor(mark_negation=True)
        cleaned = pp.clean_text("I don't like this movie, but the soundtrack is great!")
        assert cleaned == "i do not like_NEG this_NEG movie_NEG, but the soundtrack is great!"

    def test_punctuation_terminates_negation_scope(self):
        pp = TweetPreprocessor(mark_negation=True)
        cleaned = pp.clean_text("Not bad at all! Really enjoyed it.")
        assert cleaned == "not bad_NEG at_NEG all_NEG! really enjoyed it."

    def test_placeholders_are_not_negation_tagged(self):
        pp = TweetPreprocessor(
            mark_negation=True,
            url_token="<URL>",
            mention_token="<USER>",
        )
        cleaned = pp.clean_text("I cannot stand @bob https://t.co/abc")
        assert cleaned == "i cannot stand_NEG <USER> <URL>"

    def test_scope_negations_standalone_handles_unexpanded_and_curly_contractions(self):
        pp = TweetPreprocessor()
        assert pp.scope_negations("I didn’t want that") == "I didn’t want_NEG that_NEG"
        assert pp.scope_negations("") == ""

    def test_standalone_punctuation_terminates_negation_scope(self):
        pp = TweetPreprocessor(
            mark_negation=True,
            url_token="<URL>",
            mention_token="<USER>",
        )
        assert (
            pp.clean_text("I don't like https://t.co/abc. I prefer this")
            == "i do not like_NEG <URL> . i prefer this"
        )
        assert (
            pp.clean_text("I don't trust @alice! She is great")
            == "i do not trust_NEG <USER> ! she is great"
        )
        plain_pp = TweetPreprocessor(mark_negation=True)
        assert (
            plain_pp.clean_text("I don't like @alice, she lied")
            == "i do not like_NEG , she lied"
        )

    def test_quoted_and_parenthesized_tokens_respect_negation_boundaries(self):
        pp = TweetPreprocessor(mark_negation=True)
        assert (
            pp.clean_text('I do not like "this." Really great')
            == 'i do not like_NEG "this_NEG." really great'
        )
        assert pp.clean_text('"Not" bad, really good') == '"not" bad_NEG, really good'
        assert (
            pp.clean_text("(not good!) Actually fine")
            == "(not good_NEG!) actually fine"
        )

    def test_unnormalized_emoticon_does_not_reset_negation_scope(self):
        pp = TweetPreprocessor(mark_negation=True, normalize_emoticons=False)
        assert pp.clean_text("Not happy :) really") == "not happy_NEG :) really_NEG"
        assert pp.clean_text("Not happy :D really") == "not happy_NEG :d really_NEG"
        assert pp.clean_text("Not bad <3 really") == "not bad_NEG <3 really_NEG"
        assert pp.clean_text("Not a tot anymore") == "not a_NEG tot_NEG anymore_NEG"

    def test_unexpanded_typo_contractions_trigger_negation_scope(self):
        pp = TweetPreprocessor(mark_negation=True, expand_contractions=False)
        assert (
            pp.clean_text("I dont like this movie")
            == "i dont like_NEG this_NEG movie_NEG"
        )
        assert pp.scope_negations("I didnt want that") == "I didnt want_NEG that_NEG"

    def test_unnormalized_emoticons_with_punctuation_are_not_neg_tagged(self):
        pp = TweetPreprocessor(mark_negation=True, normalize_emoticons=False)
        assert pp.clean_text("Not bad :D, really good") == "not bad_NEG :d, really good"
        assert pp.clean_text("Not bad <3! Really") == "not bad_NEG <3! really"
        assert pp.clean_text("Not bad </3. Fine") == "not bad_NEG </3. fine"
        assert pp.clean_text("Not bad (:D) really") == "not bad_NEG (:d) really_NEG"
        assert pp.scope_negations("Not bad ToT! Really") == "Not bad_NEG ToT! Really"

    def test_wrapped_punct_emoticons_preserve_negation_unless_clause_ended(self):
        pp = TweetPreprocessor(mark_negation=True, normalize_emoticons=False)
        assert pp.clean_text('Not bad ":)" really') == 'not bad_NEG ":)" really_NEG'
        assert pp.clean_text("Not bad ':)' really") == "not bad_NEG ':)' really_NEG"
        assert pp.clean_text("Not bad (:) really") == "not bad_NEG (:) really_NEG"
        assert pp.clean_text('Not happy ":(" really') == 'not happy_NEG ":(" really_NEG'
        assert pp.clean_text("Not happy (:() really") == "not happy_NEG (:() really_NEG"
        assert pp.clean_text("Not bad :)) really") == "not bad_NEG :)) really_NEG"
        assert pp.clean_text('Not bad ":)," really') == 'not bad_NEG ":)," really'
        assert pp.clean_text("Not bad :), really") == "not bad_NEG :), really"
        assert pp.clean_text("Not bad :/! really") == "not bad_NEG :/! really"
        assert pp.clean_text('Not bad ":::" really') == 'not bad_NEG ":::" really'

    def test_contracted_negation_pronouns_trigger_negation_scope(self):
        pp = TweetPreprocessor(mark_negation=True)
        assert pp.clean_text("Nothing's working!") == "nothing's working_NEG!"
        assert pp.clean_text("Nobody's home") == "nobody's home_NEG"
        assert pp.clean_text("Nowhere's safe") == "nowhere's safe_NEG"
        assert pp.clean_text("Nobody'd know") == "nobody'd know_NEG"
        assert pp.clean_text("Nobody'll care") == "nobody'll care_NEG"

    def test_unicode_ellipsis_terminates_negation_scope(self):
        pp = TweetPreprocessor(mark_negation=True)
        assert pp.clean_text("Not good… really great") == "not good_NEG… really great"
        assert pp.clean_text("Not good … really great") == "not good_NEG … really great"
        assert (
            pp.clean_text('Not "good…" really great') == 'not "good_NEG…" really great'
        )
        pp_raw = TweetPreprocessor(mark_negation=True, normalize_emoticons=False)
        assert pp_raw.clean_text("Not bad :)… really") == "not bad_NEG :)… really"

    def test_standalone_scope_negations_skips_raw_urls_and_mentions(self):
        pp = TweetPreprocessor()
        assert pp.scope_negations("Not https://t.co/abc good") == (
            "Not https://t.co/abc good_NEG"
        )
        assert pp.scope_negations("Not https://t.co/abc. Good") == (
            "Not https://t.co/abc. Good"
        )
        assert pp.scope_negations("Not https://t.co/abc… Good") == (
            "Not https://t.co/abc… Good"
        )
        wiki = "https://en.wikipedia.org/wiki/Python_(programming_language)"
        assert pp.scope_negations(f"Not ({wiki}). Good") == f"Not ({wiki}). Good"
        assert pp.scope_negations("Not @alice good") == "Not @alice good_NEG"
        assert pp.scope_negations("Not @alice, good") == "Not @alice, good"
        assert pp.scope_negations("Not (@alice) good") == "Not (@alice) good_NEG"
        assert pp.scope_negations("Not email@example.com good") == (
            "Not email@example.com_NEG good_NEG"
        )


class TestBatchProcess:
    def test_preserves_length_for_mixed_and_null_items(self):
        pp = TweetPreprocessor()
        items = ["Hello!", None, "", "   ", float("nan"), 42, "Great #DayTwo"]
        out = pp.batch_process(items)
        assert len(out) == len(items)
        assert out == ["hello!", "", "", "", "", "", "great day two"]

    def test_drop_empty_filters_blank_results(self):
        pp = TweetPreprocessor()
        items = ["Hello!", None, "   ", "https://t.co/onlyurl", "Good :)"]
        assert pp.batch_process(items, drop_empty=True) == ["hello!", "good smile"]

    def test_none_input_returns_empty_list(self):
        pp = TweetPreprocessor()
        assert pp.batch_process(None) == []

    def test_accepts_generator_input(self):
        pp = TweetPreprocessor()
        gen = (t for t in ("First #Tweet", "Second #Tweet"))
        assert pp.batch_process(gen) == ["first tweet", "second tweet"]


class TestExtractFeatures:
    EXPECTED_KEYS = frozenset({
        "caps_ratio",
        "exclamation_count",
        "question_count",
        "hashtags",
        "mention_count",
        "url_count",
        "emoji_count",
        "elongated_count",
        "has_negation",
        "cleaned_text",
    })

    @pytest.mark.parametrize("invalid", [None, "", "   ", 123, math.nan])
    def test_schema_is_consistent_for_empty_and_non_string_inputs(self, invalid):
        pp = TweetPreprocessor()
        feats = pp.extract_features(invalid)
        assert set(feats.keys()) == self.EXPECTED_KEYS
        assert feats["caps_ratio"] == 0.0
        assert feats["exclamation_count"] == 0
        assert feats["question_count"] == 0
        assert feats["hashtags"] == []
        assert feats["mention_count"] == 0
        assert feats["url_count"] == 0
        assert feats["emoji_count"] == 0
        assert feats["elongated_count"] == 0
        assert feats["has_negation"] is False
        assert feats["cleaned_text"] == ""

    def test_extracts_structural_sentiment_features_accurately(self):
        pp = TweetPreprocessor()
        raw = "RT @USER: I! LOVE THIS sooooo much!! Why?! 😍 #BestDay https://t.co/xyz"
        feats = pp.extract_features(raw)

        assert set(feats.keys()) == self.EXPECTED_KEYS
        assert feats["exclamation_count"] == 4
        assert feats["question_count"] == 1
        assert feats["hashtags"] == ["BestDay"]
        assert feats["mention_count"] == 1
        assert feats["url_count"] == 1
        assert feats["emoji_count"] == 1
        assert feats["elongated_count"] == 1
        assert feats["has_negation"] is False
        # Content words exclude RT, @USER, URL -> ["I!", "LOVE", "THIS", "sooooo", "much!!", "Why?!", "😍", "#BestDay"]
        # Uppercase >1 alpha chars: LOVE, THIS -> 2/8 = 0.25
        assert feats["caps_ratio"] == 0.25
        assert feats["cleaned_text"] == "i! love this soo much!! why?! love best day"

    def test_detects_negation_in_features(self):
        pp = TweetPreprocessor()
        assert pp.extract_features("I can't stand delays")["has_negation"] is True
        assert pp.extract_features("Absolutely wonderful day")["has_negation"] is False

    def test_zero_width_only_input_returns_empty_features(self):
        pp = TweetPreprocessor()
        feats = pp.extract_features("\u200b\ufeff\xa0")
        assert set(feats.keys()) == self.EXPECTED_KEYS
        assert feats["caps_ratio"] == 0.0
        assert feats["cleaned_text"] == ""

    def test_unescapes_html_entities_before_feature_extraction(self):
        pp = TweetPreprocessor()
        feats = pp.extract_features("I can&#39;t believe it &amp; I don&#39;t care!")
        assert feats["hashtags"] == []
        assert feats["has_negation"] is True
        assert feats["exclamation_count"] == 1
        assert feats["caps_ratio"] == 0.0

    def test_ignores_url_fragments_queries_mentions_and_negations(self):
        pp = TweetPreprocessor()
        raw = (
            "Watch https://youtube.com/watch?v=123#top "
            "and https://medium.com/@alice/no-way!"
        )
        feats = pp.extract_features(raw)
        assert feats["url_count"] == 2
        assert feats["question_count"] == 0
        assert feats["exclamation_count"] == 1
        assert feats["hashtags"] == []
        assert feats["mention_count"] == 0
        assert feats["has_negation"] is False

    def test_excludes_rt_colon_and_parenthesized_mentions_from_caps_ratio(self):
        pp = TweetPreprocessor()
        feats = pp.extract_features("RT: (@USER) GREAT day")
        assert feats["mention_count"] == 1
        assert feats["caps_ratio"] == 0.5

    def test_mentions_with_negation_substrings_do_not_trigger_has_negation(self):
        pp = TweetPreprocessor()
        assert (
            pp.extract_features("RT @not_bad: I love this!")["has_negation"] is False
        )
        assert (
            pp.extract_features("Hey @dont_panic you got this!")["has_negation"]
            is False
        )
        assert (
            pp.extract_features("RT @not_bad: I do not like this")["has_negation"]
            is True
        )

    def test_skin_tone_modified_emojis_counted_accurately(self):
        pp = TweetPreprocessor()
        feats = pp.extract_features("Great job 👍🏻👏🏽")
        assert feats["emoji_count"] == 2
        assert feats["cleaned_text"] == "great job thumbs up applause"

    def test_glued_urls_and_mentions_preserve_content_word_features(self):
        pp = TweetPreprocessor()
        url_feats = pp.extract_features("GREAT(https://t.co/abc)")
        assert url_feats["url_count"] == 1
        assert url_feats["caps_ratio"] == 1.0

        mention_feats = pp.extract_features("NO!(@alice)")
        assert mention_feats["mention_count"] == 1
        assert mention_feats["caps_ratio"] == 1.0
        assert mention_feats["has_negation"] is True

        elongated_feats = pp.extract_features("SOOOOO(https://t.co/abc)")
        assert elongated_feats["url_count"] == 1
        assert elongated_feats["elongated_count"] == 1
        assert elongated_feats["caps_ratio"] == 1.0

    def test_url_boundaries_and_contracted_negation_pronouns_in_features(self):
        pp = TweetPreprocessor()
        assert pp.extract_features("awww.so cute!")["url_count"] == 0
        email_feats = pp.extract_features("Email me@www.example.com today")
        assert email_feats["url_count"] == 0
        assert email_feats["mention_count"] == 0

        for phrase in ("Nobody's home", "Nothing's wrong", "Nowhere's safe"):
            assert pp.extract_features(phrase)["has_negation"] is True
        for phrase in ("Nobody'd know", "Nobody'll care"):
            assert pp.extract_features(phrase)["has_negation"] is True
        for phrase in ("He's here", "It's fine", "They'll go"):
            assert pp.extract_features(phrase)["has_negation"] is False

    def test_extract_features_handles_bare_urls_glued_emojis_and_mixed_elongation(self):
        pp = TweetPreprocessor()
        bare_excl = pp.extract_features("I typed www.!")
        assert bare_excl["url_count"] == 0
        assert bare_excl["exclamation_count"] == 1
        assert bare_excl["elongated_count"] == 0
        assert bare_excl["cleaned_text"] == "i typed www.!"

        bare_q = pp.extract_features("I typed www.?")
        assert bare_q["url_count"] == 0
        assert bare_q["question_count"] == 1
        assert bare_q["elongated_count"] == 0
        assert bare_q["cleaned_text"] == "i typed www.?"

        real_elong = pp.extract_features("awww. so cute!")
        assert real_elong["elongated_count"] == 1
        assert real_elong["cleaned_text"] == "aww. so cute!"

        guillemet_url = pp.extract_features("See «https://t.co/abc» now")
        assert guillemet_url["url_count"] == 1
        assert guillemet_url["cleaned_text"] == "see « » now"

        glued_emoji = pp.extract_features("Check https://example.com🔥")
        assert glued_emoji["url_count"] == 1
        assert glued_emoji["emoji_count"] == 1
        assert glued_emoji["cleaned_text"] == "check fire"

        mixed_elong = pp.extract_features("SoOoOoO good!")
        assert mixed_elong["elongated_count"] == 1
        assert mixed_elong["cleaned_text"] == "soo good!"
