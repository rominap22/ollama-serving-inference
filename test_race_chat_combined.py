"""Self-contained Race Chat regression suite; use python -m unittest test_race_chat."""

# === test_race_chat.py ===
"""Regression tests for geographic routing; never writes the user's race list."""
import ast
import json
import shutil
import tempfile
import unittest
from datetime import date
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

# Load the routing functions without rendering Streamlit forms in the test runner.
source = Path(__file__).with_name('race_app.py')
tree = ast.parse(source.read_text(), filename=str(source))
ui_start = next(i for i, node in enumerate(tree.body)
                if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Attribute)
                and isinstance(node.value.func.value, ast.Name)
                and node.value.func.value.id == 'st' and node.value.func.attr == 'title')
app = ModuleType('race_app')
app.__file__ = str(source)
exec(compile(ast.Module(body=tree.body[:ui_start], type_ignores=[]), str(source), 'exec'), app.__dict__)


class LocationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / 'races.json'
        self.path.write_text(json.dumps([
            {'name': 'New York Half', 'location': 'New York City, New York', 'when': '2099-05-15', 'distance': '13.1'},
            {'name': 'San Francisco 10K', 'location': 'San Francisco, California', 'when': '2099-01-01', 'distance': '10k'},
            {'name': 'Washington state half', 'location': 'Washington', 'when': '2099-06', 'distance': '13.1'},
            {'name': 'DC half', 'location': 'Washington, District of Columbia', 'when': '2099-07', 'distance': '13.1'},
            {'name': 'Toronto 10K', 'location': 'Toronto, Ontario, Canada', 'when': '2099-08', 'distance': '10k'},
            {'name': 'Alternate', 'location_options': ['Paris, France', 'Toronto, Ontario, Canada'], 'when': '2099-09', 'distance': '10k'},
            {'name': 'Hawaii Half', 'location': 'Honolulu, Hawaii', 'when': '2099-10-01', 'distance': '13.1'},
            {'name': 'Hawaii Full', 'location': 'Honolulu, Hawaii', 'when': '2100-02-01', 'distance': '26.2'},
        ]))
        self.file_patch = patch.object(app, 'RACES_FILE', self.path)
        self.file_patch.start()
        self.chat_patch = patch.object(app.local, 'chat', side_effect=AssertionError('unexpected Gemma call'))
        self.chat_patch.start()

    def tearDown(self):
        self.chat_patch.stop()
        self.file_patch.stop()
        self.temp.cleanup()

    def names(self, location):
        return {item['name'] for item in app.find_races(location=location)['matches']}

    def route(self, query, history=None):
        return app.route_question(query, history or [])

    def test_iso_and_saved_acronyms(self):
        for term in ('NYC', 'New York City', 'New York', 'NY'):
            self.assertEqual(self.names(term), {'New York Half'}, term)
        for term in ('SF', 'San Francisco', 'CA', 'California'):
            self.assertIn('San Francisco 10K', self.names(term), term)
        for term in ('Ontario', 'ON', 'Canada', 'CAN'):
            self.assertIn('Toronto 10K', self.names(term), term)

    def test_terse_location_queries_are_fresh_and_skip_gemma(self):
        history = [{'role': 'assistant', 'content': 'NYC half', 'next_only': True,
                    'calls': [{'tool': 'find_races', 'arguments': {'location': 'NYC',
                               'race_name': 'New York Half', 'distance_km': app.HALF_KM,
                               'start_date': '2099-01-01', 'end_date': '2099-12-31'}}]}]
        cases = {
            'HI? races?': {'Hawaii Half', 'Hawaii Full'},
            'races? HI?': {'Hawaii Half', 'Hawaii Full'},
            'Hawaii: runs': {'Hawaii Half', 'Hawaii Full'},
            'events in Honolulu': {'Hawaii Half', 'Hawaii Full'},
            'SF; races?': {'San Francisco 10K'},
            'NYC races': {'New York Half'},
            'runs, NY': {'New York Half'},
            'Ontario? events?': {'Toronto 10K', 'Alternate'},
        }
        for question, expected in cases.items():
            for past in ([], history):
                plan = self.route(question, past)
                self.assertEqual(plan['route'], 'lookup', question)
                self.assertEqual(plan['race_name'], '')
                self.assertEqual((plan['distance_km'], plan['start_date'], plan['end_date']), (0, '', ''))
                self.assertFalse(plan['next_only'])
                args = {key: plan[key] for key in app.FILTERS if key != 'next_only'}
                self.assertEqual({race['name'] for race in app.find_races(**args)['matches']}, expected, question)
        self.assertEqual(self.route('CA? races?')['route'], 'clarify')
        app.local.chat.assert_not_called()

    def test_greetings_do_not_become_location_searches(self):
        for text in ('Hi', 'HI!', 'Hello', 'Hi, how are you?'):
            self.assertIsNone(app.terse_place_lookup(text), text)
        for text in ('Hi', 'HI!', 'Hello', 'Hi, how are you?'):
            self.assertEqual(self.route(text)['route'], 'general', text)
        app.local.chat.assert_not_called()

    def test_qualifiers_must_match_same_location(self):
        for term in ('Washington DC', 'Washington dc', 'Washington, D.C.', 'Washington, District of Columbia'):
            self.assertEqual(self.names(term), {'DC half'}, term)
        self.assertEqual(self.names('Paris, Canada'), set())
        self.assertEqual(self.names('Toronto, Canada'), {'Toronto 10K', 'Alternate'})
        self.assertEqual(self.names('Toronto, California'), set())
        # An unresolved choice between countries is not definitely in Canada.
        self.assertEqual(self.names('Canada'), {'Toronto 10K'})
        self.assertIn('San Francisco 10K', self.names('United States'))

    def test_direct_next_and_name_order(self):
        for question in ('When is my next race in NYC?', 'When is my next NYC race?',
                         'Next NYC race?', 'When is NYC race?', 'When is the next NYC race?',
                         'What is my next race in New York City?'):
            plan = self.route(question)
            self.assertEqual(plan['route'], 'lookup', question)
            self.assertEqual(plan['race_name'], '')
            self.assertTrue(plan['next_only'])
            args = {k: v for k, v in plan.items() if k not in ('route', 'next_only')}
            self.assertEqual(app.find_races(**args)['matches'][0]['name'], 'New York Half')

    def test_followup_preserves_filters_and_replaces_name(self):
        previous = {'race_name': 'Old named race', 'location': 'SF', 'distance_km': app.HALF_KM,
                    'start_date': '2099-01-01', 'end_date': '2099-12-31'}
        history = [{'role': 'assistant', 'content': 'No match', 'next_only': True,
                    'calls': [{'tool': 'find_races', 'arguments': previous, 'result': {'matches': []}}]}]
        plan = self.route('What about NYC?', history)
        self.assertEqual(plan['location'], 'NYC')
        self.assertEqual(plan['race_name'], '')
        self.assertEqual(plan['distance_km'], app.HALF_KM)
        self.assertEqual(plan['start_date'], '2099-01-01')
        self.assertEqual(plan['end_date'], '2099-12-31')
        self.assertTrue(plan['next_only'])
        self.assertEqual(self.route('What about Washington DC?', history)['location'], 'Washington DC')

    def test_explicit_overall_next_clears_stale_filters(self):
        previous = {'race_name': 'New York Half', 'location': 'NYC',
                    'distance_km': app.HALF_KM, 'start_date': '2099-05-01',
                    'end_date': '2099-12-31', 'ultra_only': True,
                    'min_distance': '10k', 'max_distance': '50k',
                    'min_inclusive': False, 'max_inclusive': False}
        history = [{'role': 'assistant', 'content': 'New York Half', 'next_only': True,
                    'calls': [{'tool': 'find_races', 'arguments': previous}]},
                   {'role': 'user', 'content': 'what is tokyo'},
                   {'role': 'assistant', 'content': 'Tokyo is a city.', 'calls': []}]
        for question in ('not half just next race', 'No, not a half marathon, just my next race',
                         'just the next race', 'next race overall',
                         'When is my next race anywhere?', 'Start over and find my next race',
                         'Ignore previous filters and show me the next race'):
            plan = self.route(question, history)
            self.assertEqual(plan['route'], 'lookup', question)
            self.assertTrue(plan['next_only'])
            expected = {key: value for key, value in app.FILTERS.items() if key != 'next_only'}
            expected['start_date'] = date.today().isoformat()
            self.assertEqual({key: plan[key] for key in expected}, expected, question)
            self.assertEqual(app.find_races(**expected)['matches'][0]['name'], 'San Francisco 10K')

    def test_unqualified_next_race_starts_fresh(self):
        previous = {'race_name': 'New York Half', 'location': 'NYC',
                    'distance_km': app.HALF_KM, 'start_date': '2099-05-01',
                    'end_date': '2099-12-31', 'min_distance': '10k',
                    'max_distance': '50k', 'ultra_only': True}
        history = [{'role': 'assistant', 'content': 'The New York race', 'next_only': False,
                    'calls': [{'tool': 'find_races', 'arguments': previous}]}]
        for question in ('when is my next race', "When's my next race?", "What's my next race?",
                         'what is the next race I have', 'my next race?', 'Next race!',
                         'Show me my next race', 'Find the next scheduled race',
                         'whens my next race'):
            plan = self.route(question, history)
            self.assertEqual(plan['route'], 'lookup', question)
            self.assertTrue(plan['next_only'], question)
            expected = {key: value for key, value in app.FILTERS.items() if key != 'next_only'}
            expected['start_date'] = date.today().isoformat()
            self.assertEqual({key: plan[key] for key in expected}, expected, question)
            self.assertEqual(app.find_races(**expected)['matches'][0]['name'], 'San Francisco 10K')
        app.local.chat.assert_not_called()

    def test_overall_reset_does_not_take_qualified_followups(self):
        for question in ('just next race in NYC', 'next half marathon overall',
                         'start over and find my next race in NYC', 'when is my next half marathon?',
                         'what is my next race in 2099?', 'which one is next?',
                         'which of those races is next?', 'whens my next', 'what about NYC?',
                         'not half, next race in SF'):
            self.assertFalse(app.explicit_next_overall(question), question)

    def test_no_match_correction_and_fresh_search(self):
        first = self.route('What half marathons do I have in SF in 2099?')
        args = {k: v for k, v in first.items() if k not in ('route', 'next_only')}
        self.assertEqual(app.find_races(**args)['matches'], [])
        history = [{'role': 'assistant', 'content': 'No match', 'next_only': False,
                    'calls': [{'tool': 'find_races', 'arguments': args}]}]
        for wording in ('How about NYC instead?', 'Try NYC instead', 'What about New York City?'):
            corrected = self.route(wording, history)
            self.assertEqual(corrected['distance_km'], app.HALF_KM, wording)
            self.assertEqual((corrected['start_date'], corrected['end_date']),
                             ('2099-01-01', '2099-12-31'))
            self.assertEqual(corrected['race_name'], '')
            selected = {k: v for k, v in corrected.items() if k not in ('route', 'next_only')}
            self.assertEqual(app.find_races(**selected)['matches'][0]['name'], 'New York Half')
        for wording in ('Find races in Toronto', 'Start over and find races in Toronto',
                        'Ignore previous filters and show me races in Toronto'):
            fresh = self.route(wording, history)
            self.assertEqual((fresh['location'], fresh['distance_km'], fresh['start_date'], fresh['end_date']),
                             ('Toronto', 0, '', ''), wording)

    def test_count_then_next_and_general_interruption(self):
        history = [{'role': 'user', 'content': 'How many half marathons do I have?'},
                   {'role': 'assistant', 'content': 'You have three.', 'route': 'count', 'next_only': False,
                    'calls': [{'tool': 'find_races', 'arguments': {'distance_km': app.HALF_KM}}]}]
        for wording in ('Which one is next?', 'Which of those races comes first?', 'When is the next one?'):
            plan = self.route(wording, history)
            self.assertEqual(plan['distance_km'], app.HALF_KM, wording)
            self.assertTrue(plan['next_only'])
            selected = {k: plan[k] for k in app.FILTERS if k != 'next_only'}
            self.assertEqual(app.find_races(**selected)['matches'][0]['name'], 'New York Half')
        history.extend([{'role': 'user', 'content': 'What is Tokyo?'},
                        {'role': 'assistant', 'content': 'A city in Japan.', 'route': 'general', 'calls': []}])
        explicit = self.route('Which of those races comes first?', history)
        self.assertEqual(explicit['distance_km'], app.HALF_KM)
        self.assertEqual(self.route('Which one is next?', history)['route'], 'clarify')
        followup = self.route('How about races in Toronto?', history)
        self.assertEqual(followup['location'], 'Toronto')
        self.assertEqual(followup['distance_km'], app.HALF_KM)

    def test_ambiguous_reference_and_resolution(self):
        history = [{'role': 'assistant', 'content': 'Search results', 'next_only': False,
                    'calls': [{'tool': 'find_races', 'arguments': {'distance_km': app.HALF_KM}}]},
                   {'role': 'user', 'content': 'What is Tokyo?'},
                   {'role': 'assistant', 'content': 'A city.', 'route': 'general', 'calls': []}]
        plan = self.route('What about NYC?', history)
        self.assertEqual(plan['route'], 'clarify')
        self.assertIn('saved races', plan['message'])
        history.append({'role': 'assistant', 'content': plan['message'], 'route': 'clarify', 'calls': [],
                        'pending_clarification': plan['pending_clarification']})
        race = self.route('My races', history)
        self.assertEqual((race['location'], race['distance_km']), ('NYC', app.HALF_KM))
        general = self.route('General information', history)
        self.assertEqual((general['route'], general['general_question']), ('general', 'What is NYC?'))

    def test_return_to_a_specific_earlier_search(self):
        history = [
            {'role': 'assistant', 'content': 'NYC halves', 'next_only': False,
             'calls': [{'tool': 'find_races', 'arguments': {'location': 'NYC', 'distance_km': app.HALF_KM,
                        'start_date': '2099-01-01', 'end_date': '2099-12-31'}}]},
            {'role': 'assistant', 'content': 'SF races', 'next_only': False,
             'calls': [{'tool': 'find_races', 'arguments': {'location': 'SF'}}]},
            {'role': 'assistant', 'content': 'General answer', 'route': 'general', 'calls': []}]
        for wording in ('Go back to the NYC search', 'Resume my New York City races',
                         'Return to the earlier half marathon search'):
            plan = self.route(wording, history)
            self.assertEqual((plan['location'], plan['distance_km'], plan['end_date']),
                             ('NYC', app.HALF_KM, '2099-12-31'), wording)
        self.assertEqual(self.route('Go back to the earlier race search', history)['route'], 'clarify')
        self.assertEqual(self.route('Return to the Boston race search', history)['route'], 'clarify')
        self.assertIsNone(app.previous_race_lookup('What was the previous marathon world record?', history))

    def test_general_history_excludes_saved_races(self):
        history = [{'role': 'user', 'content': 'What is Tokyo?'},
                   {'role': 'assistant', 'content': 'A city.', 'route': 'general', 'calls': []},
                   {'role': 'user', 'content': 'List my races'},
                   {'role': 'assistant', 'content': 'Private race results', 'route': 'lookup',
                    'calls': [{'tool': 'find_races', 'arguments': {}}]}]
        app.local.chat.side_effect = None
        app.local.chat.return_value = SimpleNamespace(message=SimpleNamespace(content='A general answer.'))
        self.assertEqual(app.answer_general('What country is that in?', history), 'A general answer.')
        messages = app.local.chat.call_args.kwargs['messages']
        self.assertIn('What is Tokyo?', [m['content'] for m in messages])
        self.assertNotIn('Private race results', [m['content'] for m in messages])
        self.assertEqual(messages[-1]['content'], 'What country is that in?')

    def test_change_category_and_year_in_followup(self):
        history = [{'role': 'assistant', 'content': 'Search results', 'next_only': False,
                    'calls': [{'tool': 'find_races', 'arguments': {'distance_km': app.HALF_KM,
                               'start_date': '2098-01-01', 'end_date': '2098-12-31'}}]}]
        plan = self.route('How about marathons in Toronto in 2099?', history)
        self.assertEqual((plan['location'], plan['distance_km'], plan['start_date'], plan['end_date']),
                         ('Toronto', app.MARATHON_KM, '2099-01-01', '2099-12-31'))

    def test_category_and_year(self):
        plan = self.route('What half marathons do I have in NYC in 2099?')
        self.assertEqual(plan['distance_km'], app.HALF_KM)
        self.assertEqual((plan['start_date'], plan['end_date']), ('2099-01-01', '2099-12-31'))
        self.assertEqual(plan['race_name'], '')

    def test_ambiguous_codes_are_not_guessed(self):
        self.assertEqual(self.route('What races do I have in CA?')['route'], 'clarify')
        self.assertEqual(self.route('What races do I have in Canada?')['route'], 'lookup')
        self.assertEqual(self.route('What races do I have in California?')['route'], 'lookup')

    def test_non_lookup_not_taken_over(self):
        for query in ('How long is a marathon?', 'When is the New York City Marathon?',
                      'What races are within 20 miles of NYC?', 'How many races do I have in NYC?'):
            self.assertIsNone(app.clear_place_lookup(query, []), query)


class ConversationIntegrationTests(unittest.TestCase):
    def setUp(self):
        from streamlit.testing.v1 import AppTest
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        shutil.copy2(Path(__file__).with_name('race_app.py'), root / 'race_app.py')
        shutil.copy2(Path(__file__).with_name('race_chat_tool_prompt.md'), root / 'race_chat_tool_prompt.md')
        (root / 'races.json').write_text(json.dumps([
            {'name': 'Early 10K', 'location': 'San Francisco, California', 'when': '2099-01-01', 'distance': '10k'},
            {'name': 'NYC Half', 'location': 'New York City, New York', 'when': '2099-05-15', 'distance': '13.1'},
            {'name': 'Hawaii Half', 'location': 'Honolulu, Hawaii', 'when': '2099-10-01', 'distance': '13.1'},
            {'name': 'Hawaii Full', 'location': 'Honolulu, Hawaii', 'when': '2100-02-01', 'distance': '26.2'},
            {'name': 'Solvang Half', 'location': 'Solvang, California', 'when': '2101-05-08', 'distance': '13.1'},
        ]))
        self.at = AppTest.from_file(str(root / 'race_app.py'), default_timeout=30).run()

    def tearDown(self):
        self.temp.cleanup()

    def say(self, text):
        self.at.chat_input[0].set_value(text).run()
        self.assertFalse(self.at.exception)
        self.assertFalse(self.at.error)
        return self.at.session_state['race_chat_history'][-1]

    def test_count_no_match_correction_and_reset(self):
        count = self.say('How many half marathons do I have?')
        self.assertEqual(count['route'], 'count')
        self.assertIn('NYC Half', self.say('Which one comes next?')['content'])
        self.assertIn('No saved races', self.say('How about SF instead?')['content'])
        corrected = self.say('What about NYC instead?')
        self.assertIn('NYC Half', corrected['content'])
        self.assertEqual(corrected['calls'][0]['arguments']['location'], 'NYC')
        self.assertIn('Early 10K', self.say('Not half, just my next race')['content'])

    def test_unqualified_next_after_a_specific_race(self):
        with patch('ollama.Client.chat', side_effect=AssertionError('clear lookup should skip Gemma')) as chat:
            first = self.say('when is the solvang one')
            self.assertIn('Solvang Half', first['content'])
            second = self.say('when is my next race')
            self.assertIn('Early 10K', second['content'])
            args = second['calls'][0]['arguments']
            self.assertEqual((args['location'], args['race_name'], args['distance_km'], args['end_date']),
                             ('', '', 0, ''))
            self.assertEqual(chat.call_count, 0)

    def test_terse_location_question_in_fresh_chat(self):
        with patch('ollama.Client.chat', side_effect=AssertionError('unexpected Gemma call')):
            reply = self.say('HI? races?')
            self.assertIn('Hawaii Half', reply['content'])
            self.assertIn('Hawaii Full', reply['content'])
            self.assertEqual(reply['calls'][0]['arguments']['location'], 'HI')
            self.assertEqual(reply['calls'][0]['arguments']['distance_km'], 0)
            self.assertIn('NYC Half', self.say('races? NYC?')['content'])

    def test_clarify_and_resume_after_general_turn(self):
        self.say('What half marathons do I have in SF in 2099?')
        history = self.at.session_state['race_chat_history']
        history.extend([{'role': 'user', 'content': 'What is Tokyo?'},
                        {'role': 'assistant', 'content': 'A city.', 'route': 'general', 'calls': []}])
        ambiguous = self.say('How about NYC?')
        self.assertEqual(ambiguous['route'], 'clarify')
        resumed = self.say('Saved races')
        self.assertIn('NYC Half', resumed['content'])
        args = resumed['calls'][0]['arguments']
        self.assertEqual((args['location'], args['distance_km'], args['end_date']),
                         ('NYC', app.HALF_KM, '2099-12-31'))

# === test_chronological.py ===
"""Table-driven chronological and multi-turn regressions using temporary data."""
import json
import shutil
import tempfile
import unittest
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from streamlit.testing.v1 import AppTest


class FrozenDate(date):
    @classmethod
    def today(cls):
        return cls(2030, 6, 15)


FIXTURE = [
    {'name': 'Today Half A', 'location': 'San Francisco, California', 'when': '2030-06-15', 'distance': '13.1'},
    {'name': 'Today Half B', 'location': 'Honolulu, Hawaii', 'when': '2030-06-15', 'distance': '13.1'},
    {'name': 'Today 10K', 'location': 'San Francisco, California', 'when': '2030-06-15', 'distance': '10k'},
    {'name': 'Past Exact', 'location': 'San Francisco, California', 'when': '2030-06-14', 'distance': '13.1'},
    {'name': 'Soon Full', 'location': 'San Francisco, California', 'when': '2030-06-17', 'distance': '26.2'},
    {'name': 'NY Half', 'location': 'New York City, New York', 'when': '2030-07-05', 'distance': '13.1'},
    {'name': 'Later Half', 'location': 'San Francisco, California', 'when': '2030-12-10', 'distance': '13.1'},
    {'name': 'Past Month', 'location': 'San Francisco, California', 'when': '2030-05', 'distance': '13.1'},
    {'name': 'This Month', 'location': 'New York City, New York', 'when': '2030-06', 'distance': '13.1'},
    {'name': 'Future Month', 'location': 'San Francisco, California', 'when': '2030-07', 'distance': '13.1'},
    {'name': 'This Year', 'location': 'San Francisco, California', 'year': 2030, 'distance': '5k'},
    {'name': 'Future Year', 'location': 'San Francisco, California', 'year': 2031, 'distance': '5k'},
    {'name': 'Undated', 'location': 'San Francisco, California', 'distance': '5k'},
]

ALL_ORDER = ['Past Exact', 'Today Half A', 'Today Half B', 'Today 10K', 'Soon Full',
             'NY Half', 'Later Half', 'Past Month', 'This Month', 'Future Month',
             'This Year', 'Future Year', 'Undated']
UPCOMING_ORDER = ['Today Half A', 'Today Half B', 'Today 10K', 'Soon Full', 'NY Half',
                  'Later Half', 'This Month', 'Future Month', 'This Year', 'Future Year']


def prior(args, matches=None):
    return [{'role': 'user', 'content': 'Earlier race search'},
            {'role': 'assistant', 'content': 'Earlier results', 'next_only': False, 'route': 'lookup',
             'calls': [{'tool': 'find_races', 'arguments': args,
                        'result': {'matches': [] if matches is None else matches}}]}]


class ChronologicalConversationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        source = Path(__file__).with_name('race_app.py').read_text()
        frozen = ('from datetime import date as _Date\n'
                  'class date(_Date):\n'
                  '    @classmethod\n'
                  '    def today(cls):\n'
                  '        return cls(2030, 6, 15)')
        self.assertEqual(source.count('from datetime import date'), 1)
        (root / 'race_app.py').write_text(source.replace('from datetime import date', frozen, 1))
        (root / 'race_chat_tool_prompt.md').write_text(Path(__file__).with_name('race_chat_tool_prompt.md').read_text())
        (root / 'races.json').write_text(json.dumps(FIXTURE))
        self.at = AppTest.from_file(str(root / 'race_app.py'), default_timeout=30).run()
        self.assertFalse(self.at.exception)

    def tearDown(self):
        self.temp.cleanup()

    def ask(self, history, question):
        self.at.session_state['race_chat_history'] = history
        with patch('ollama.Client.chat', side_effect=AssertionError('Unexpected model call')):
            self.at.chat_input[0].set_value(question).run()
        self.assertFalse(self.at.exception, [e.value for e in self.at.exception])
        self.assertFalse(self.at.error, [e.value for e in self.at.error])
        turn = self.at.session_state['race_chat_history'][-1]
        self.assertEqual(turn['route'], 'lookup', question)
        call = turn['calls'][0]
        self.assertEqual(call['tool'], 'find_races')
        return turn, call['arguments'], [item['name'] for item in call['result']['matches']]

    def test_independent_questions_clear_every_prior_scope(self):
        histories = {
            'named event': prior({'race_name': 'Later Half', 'location': 'San Francisco',
                                  'distance_km': 21.0975, 'start_date': '2030-10-01', 'end_date': '2030-12-31'}),
            'city': prior({'location': 'NYC', 'distance_km': 10, 'end_date': '2031-12-31'}),
            'category': prior({'distance_km': 42.195, 'min_distance': '10k'}),
            'no match': prior({'race_name': 'Missing event', 'location': 'NYC', 'distance_km': 10}),
            'general intervenes': prior({'location': 'NYC', 'distance_km': 21.0975}) + [
                {'role': 'user', 'content': 'What is Tokyo?'},
                {'role': 'assistant', 'content': 'A city in Japan.', 'route': 'general', 'calls': []}],
        }
        cases = [
            ('when is my next race', 0, 'Today Half A'),
            ('when is the next half', 21.0975, 'Today Half A'),
            ("What's my next half marathon?", 21.0975, 'Today Half A'),
            ('Find my earliest half', 21.0975, 'Today Half A'),
            ('When is my next full marathon?', 42.195, 'Soon Full'),
            ('What is the next 10k?', 10, 'Today 10K'),
        ]
        for prior_name, history in histories.items():
            for question, distance, expected in cases:
                with self.subTest(prior=prior_name, question=question):
                    turn, args, names = self.ask(history, question)
                    self.assertEqual((args['race_name'], args['location'], args['distance_km']), ('', '', distance))
                    self.assertEqual((args['start_date'], args['end_date']), ('2030-06-15', ''))
                    self.assertEqual((args['min_distance'], args['max_distance'], args['ultra_only']), ('', '', False))
                    self.assertTrue(turn['next_only'])
                    self.assertEqual(names[0], expected)
                    self.assertIn(expected, turn['content'])

    def test_scope_and_references(self):
        history = prior({'location': 'NYC', 'distance_km': 21.0975,
                         'start_date': '2030-01-01', 'end_date': '2030-12-31'})
        cases = [
            ('When is the next half in SF?', 'sf', 21.0975, '', 'Today Half A'),
            ('Next marathon in SF', 'sf', 42.195, '', 'Soon Full'),
            ('When is my next half in NYC in 2030?', 'nyc', 21.0975, '2030-12-31', 'NY Half'),
            ('Which one is next?', 'nyc', 21.0975, '2030-12-31', 'NY Half'),
        ]
        for question, location, distance, end, expected in cases:
            with self.subTest(question=question):
                turn, args, names = self.ask(history, question)
                self.assertEqual(args['location'].casefold(), location)
                self.assertEqual(args['distance_km'], distance)
                self.assertEqual(args['end_date'], end)
                self.assertEqual(args['race_name'], '')
                self.assertEqual(args['start_date'], '2030-06-15')
                self.assertEqual(names[0], expected)
                self.assertTrue(turn['next_only'])

    def test_lists_use_existing_precision_then_date_policy(self):
        for question in ('List my races by date', 'Show my races in chronological order'):
            with self.subTest(question=question):
                turn, args, names = self.ask(prior({'location': 'NYC'}), question)
                self.assertEqual((args['location'], args['start_date'], args['end_date']), ('', '', ''))
                self.assertFalse(turn['next_only'])
                self.assertEqual(names, ALL_ORDER)
        turn, args, names = self.ask(prior({'race_name': 'Later Half'}),
                                     'Show upcoming races in chronological order')
        self.assertEqual(args['start_date'], '2030-06-15')
        self.assertFalse(turn['next_only'])
        self.assertEqual(names, UPCOMING_ORDER)
        self.assertNotIn('Past Exact', names)
        self.assertNotIn('Past Month', names)
        self.assertNotIn('Undated', names)
        self.assertIn('This Month', names)
        self.assertIn('This Year', names)

    def test_explicit_year_and_ties(self):
        turn, args, names = self.ask([], 'What is my next race in 2031?')
        self.assertEqual((args['start_date'], args['end_date']), ('2031-01-01', '2031-12-31'))
        self.assertEqual(names, ['Future Year'])
        turn, args, names = self.ask([], 'What are my next half marathons?')
        self.assertFalse(turn['next_only'])
        self.assertEqual(names[:2], ['Today Half A', 'Today Half B'])
        self.assertIn('This Month', names)


class ModelFallbackSafetyTests(unittest.TestCase):
    def test_model_uses_shared_tool_and_validates_exclusive_bound(self):
        call = SimpleNamespace(function=SimpleNamespace(name='search_saved_races', arguments={
            'route': 'lookup', 'mode': 'all', 'race_category': 'none',
            'changes': {'min_distance': 32.187, 'min_inclusive': True}}))
        response = SimpleNamespace(message=SimpleNamespace(content='', tool_calls=[call]))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'races.json'
            path.write_text(json.dumps(FIXTURE))
            with patch.object(app, 'RACES_FILE', path), \
                 patch.object(app.local, 'chat', return_value=response) as chat:
                plan = app.route_question('List my events longer than 20 miles', [])
        self.assertEqual(plan['route'], 'lookup')
        self.assertEqual(plan['min_distance'], '20 miles')
        self.assertFalse(plan['min_inclusive'])
        kwargs = chat.call_args.kwargs
        self.assertEqual(kwargs['tools'], [app.SAVED_RACE_TOOL])
        self.assertEqual(kwargs['messages'][0]['content'], Path(app.__file__).with_name('race_chat_tool_prompt.md').read_text())

    def test_unreferenced_model_output_cannot_reintroduce_old_event_or_place(self):
        response = SimpleNamespace(message=SimpleNamespace(content=json.dumps({
            'route': 'lookup', 'reuse_last_lookup': True, 'mode': 'next',
            'race_category': 'none', 'event_evidence': 'half', 'location_evidence': '',
            'changes': {'race_name': 'Later Half', 'location': 'NYC', 'distance_km': 21.0975,
                        'start_date': '2031-01-01', 'end_date': '2031-12-31'},
        })))
        with patch.object(app, 'date', FrozenDate), patch.object(app.local, 'chat', return_value=response):
            history = prior({'location': 'NYC', 'race_name': 'Later Half', 'end_date': '2031-12-31'})
            plan = app.route_question('When will my next half be?', history)
        self.assertEqual(plan['route'], 'lookup')
        self.assertEqual((plan['race_name'], plan['location'], plan['distance_km']), ('', '', app.HALF_KM))
        self.assertEqual((plan['start_date'], plan['end_date']), ('2030-06-15', ''))
        self.assertTrue(plan['next_only'])

# === test_counts_ranges.py ===
"""Direct count/range tests: temporary saved data, no model calls."""
import unittest
from unittest.mock import patch



class CountRangeTests(ChronologicalConversationTests):
    def run_query(self, question, history=None):
        if history is not None:
            self.at.session_state['race_chat_history'] = history
        with patch('ollama.Client.chat', side_effect=AssertionError('Unexpected model call')):
            self.at.chat_input[0].set_value(question).run()
        self.assertFalse(self.at.exception, [e.value for e in self.at.exception])
        self.assertFalse(self.at.error, [e.value for e in self.at.error])
        turn = self.at.session_state['race_chat_history'][-1]
        return turn, turn['calls'][0] if turn['calls'] else None

    def test_counts_start_clean_after_next_5k(self):
        previous = [{'role': 'assistant', 'content': 'old 5k', 'route': 'lookup', 'next_only': True,
                     'calls': [{'tool': 'find_races', 'arguments': {'race_name': 'This Year',
                                'location': 'SF', 'distance_km': 5, 'start_date': '2030-06-15'}}]}]
        for question in ('how many halfs total', 'How many halves do I have?',
                         'Count my saved half marathons', 'How many half marathons are in my saved list?'):
            with self.subTest(question=question):
                turn, call = self.run_query(question, previous.copy())
                self.assertEqual(turn['route'], 'count')
                args = call['arguments']
                self.assertEqual((args['race_name'], args['location'], args['start_date'],
                                  args['end_date'], args['distance_km']), ('', '', '', '', 21.0975))
                self.assertEqual(len(call['result']['matches']), 8)
                self.assertIn('8 saved races match', turn['content'])
                self.assertFalse(turn['next_only'])

    def test_location_counts_and_range_counts_share_list_filters(self):
        for question, expected in [('how many races in California', 10),
                                   ('how many half marathons in California from April through June 2030', 3),
                                   ('count halfs from April 1 through June 30, 2030 in California', 3)]:
            with self.subTest(question=question):
                turn, call = self.run_query(question, [])
                self.assertEqual(turn['route'], 'count')
                self.assertEqual(len(call['result']['matches']), expected)
                self.assertIn(str(expected) + ' saved races match', turn['content'])
                self.assertEqual(call['arguments']['location'].casefold(), 'california')
        count, cc = self.run_query('how many half marathons in California from April through June 2030', [])
        listing, lc = self.run_query('list half marathons in California from April through June 2030', [])
        self.assertEqual(cc['arguments'], lc['arguments'])
        self.assertEqual(cc['result']['matches'], lc['result']['matches'])
        self.assertIn('Partially dated entries', listing['content'])
        self.assertIn('incomplete or tentative date', count['content'])
        self.assertEqual((lc['arguments']['start_date'], lc['arguments']['end_date']),
                         ('2030-04-01', '2030-06-30'))

    def test_inclusive_days_partial_and_undated(self):
        turn, call = self.run_query('list races between 2030-06-15 and 2030-06-15', [])
        names = [r['name'] for r in call['result']['matches']]
        self.assertEqual(names, ['Today Half A', 'Today Half B', 'Today 10K', 'This Month', 'This Year'])
        self.assertIn('June 2030 (day TBD)', turn['content'])
        self.assertIn('2030 (date TBD)', turn['content'])
        self.assertNotIn('Undated', names)

    def test_followup_count_preserves_referred_set_not_next_mode(self):
        first, _ = self.run_query('list half marathons in California from April through June 2030', [])
        count, call = self.run_query('how many of those races?')
        self.assertEqual(count['route'], 'count')
        self.assertEqual(len(call['result']['matches']), 3)
        self.assertEqual(call['arguments']['location'].casefold(), 'california')
        self.assertEqual(call['arguments']['distance_km'], 21.0975)
        self.assertFalse(count['next_only'])
        self.run_query('list races in California from April through June 2030', [])
        narrowed, call = self.run_query('how many of those are half marathons?')
        self.assertEqual(len(call['result']['matches']), 3)
        self.assertEqual(call['arguments']['distance_km'], 21.0975)
        self.assertEqual(call['arguments']['location'].casefold(), 'california')
        self.assertEqual(call['arguments']['start_date'], '2030-04-01')

    def test_year_counts_start_fresh_after_a_marathon(self):
        previous = [{'role': 'assistant', 'content': 'old marathon', 'route': 'lookup', 'next_only': True,
                     'calls': [{'tool': 'find_races', 'arguments': {'race_name': 'Soon Full',
                                'location': 'SF', 'distance_km': 42.195, 'start_date': '2030-06-15'}}]}]
        for question in ('how many races in 2030', 'just total races in 2030',
                         'How many saved runs for 2030?', 'How many races are there in 2030?',
                         'Count my events during the year 2030'):
            with self.subTest(question=question):
                turn, call = self.run_query(question, previous.copy())
                self.assertEqual(turn['route'], 'count')
                args = call['arguments']
                self.assertEqual((args['race_name'], args['location'], args['distance_km']), ('', '', 0))
                self.assertEqual((args['start_date'], args['end_date']), ('2030-01-01', '2030-12-31'))
                self.assertEqual(len(call['result']['matches']), 11)
                self.assertIn('11 saved races match', turn['content'])
                self.assertIn('incomplete or tentative date', turn['content'])
                self.assertFalse(turn['next_only'])

    def test_year_and_location_in_either_order(self):
        for question in ('how many races in California in 2030',
                         'count races for 2030 in California',
                         'total races in California for 2030'):
            with self.subTest(question=question):
                turn, call = self.run_query(question, [])
                self.assertEqual(turn['route'], 'count')
                self.assertEqual(call['arguments']['location'].casefold(), 'california')
                self.assertEqual((call['arguments']['start_date'], call['arguments']['end_date']),
                                 ('2030-01-01', '2030-12-31'))
                self.assertEqual(len(call['result']['matches']), 8)
        turn, call = self.run_query('how many half marathons in California in 2030', [])
        self.assertEqual(call['arguments']['distance_km'], 21.0975)
        self.assertEqual(len(call['result']['matches']), 5)

    def test_year_boundaries_are_inclusive(self):
        import json
        from pathlib import Path
        path = Path(self.temp.name) / 'races.json'
        entries = json.loads(path.read_text())
        entries += [{'name': 'First day', 'when': '2030-01-01', 'location': 'Hawaii', 'distance': '5k'},
                    {'name': 'Last day', 'when': '2030-12-31', 'location': 'Hawaii', 'distance': '5k'},
                    {'name': 'Previous day', 'when': '2029-12-31', 'location': 'Hawaii', 'distance': '5k'},
                    {'name': 'Following day', 'when': '2031-01-01', 'location': 'Hawaii', 'distance': '5k'}]
        path.write_text(json.dumps(entries))
        turn, call = self.run_query('count races in 2030', [])
        names = {entry['name'] for entry in call['result']['matches']}
        self.assertTrue({'First day', 'Last day', 'This Month', 'This Year'} <= names)
        self.assertTrue({'Previous day', 'Following day', 'Undated'}.isdisjoint(names))
        self.assertEqual(len(names), 13)

    def test_general_questions_do_not_become_counts(self):
        for question in ('How long is a marathon in 2030?', 'How many miles are in a marathon?',
                         'What happened in 2030?'):
            with self.subTest(question=question):
                self.assertIsNone(app.saved_count_or_range(question, []))

    def test_ambiguous_or_incomplete_range_clarifies(self):
        for query in ('list races from April through June',
                      'list races between 2030-07-01 and 2030-06-01'):
            with self.subTest(query=query):
                turn, call = self.run_query(query, [])
                self.assertEqual(turn['route'], 'clarify')
                self.assertIsNone(call)

# === test_attributes.py ===
"""Saved race attribute routing; tests use only temporary race data."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

ATTRIBUTES_DATA = [
    {'name': 'Meadow Valley Half', 'location': 'Oakridge, Oregon', 'when': '2030-05-08', 'distance': '13.1'},
    {'name': 'Harbor Dash', 'location': 'Portland, Oregon', 'when': '2030-01-10', 'distance': '10k'},
    {'name': 'Mountain Challenge', 'location': 'Bend, Oregon', 'when': '2031-06', 'distance': '26.2', 'note': 'Tentative'},
    {'name': 'Island Run', 'location': 'Honolulu, Hawaii', 'year': 2032, 'distance': '5k'},
    {'name': 'Prairie Trail', 'location': 'Boise, Idaho', 'distance': '15k'},
    {'name': 'Meadow Classic', 'location': 'Springfield, Oregon', 'when': '2031-09-02', 'distance': '5k'},
    {'name': 'Summer Classic', 'location': 'Springfield, Oregon', 'when': '2032-08-15', 'distance': '10k'},
    {'name': 'Annual Turkey Run', 'location': 'Eugene, Oregon', 'when': '2030-11-20', 'distance': '10k'},
    {'name': 'Annual Turkey Run', 'location': 'Eugene, Oregon', 'when': '2031-11-27', 'distance': '10k'},
]


class AttributeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        source = Path(__file__).with_name('race_app.py').read_text()
        frozen = ('from datetime import date as _Date\nclass date(_Date):\n'
                  '    @classmethod\n    def today(cls):\n        return cls(2029, 12, 24)')
        (root / 'race_app.py').write_text(source.replace('from datetime import date', frozen, 1))
        (root / 'race_chat_tool_prompt.md').write_text(Path(__file__).with_name('race_chat_tool_prompt.md').read_text())
        (root / 'races.json').write_text(json.dumps(ATTRIBUTES_DATA))
        self.at = AppTest.from_file(str(root / 'race_app.py'), default_timeout=30).run()

    def tearDown(self):
        self.temp.cleanup()

    def ask(self, question, history=None):
        if history is not None:
            self.at.session_state['race_chat_history'] = history
        with patch('ollama.Client.chat', side_effect=AssertionError('unexpected model call')):
            self.at.chat_input[0].set_value(question).run()
        self.assertFalse(self.at.exception, [e.value for e in self.at.exception])
        self.assertFalse(self.at.error, [e.value for e in self.at.error])
        return self.at.session_state['race_chat_history'][-1]

    def test_explicit_location_overrides_previous_race(self):
        first = self.ask('When is my next race?', [])
        self.assertIn('Harbor Dash', first['content'])
        turn = self.ask('What month is the Oakridge one in?')
        self.assertEqual(turn['route'], 'attribute')
        self.assertIn('Meadow Valley Half', turn['content'])
        self.assertIn('May 2030', turn['content'])
        self.assertIn('May 8, 2030', turn['content'])
        self.assertEqual(turn['calls'][0]['arguments']['race_name'], 'Meadow Valley Half')
        self.assertEqual(turn['calls'][0]['arguments']['location'], 'Oakridge, Oregon')
        self.assertEqual(turn['calls'][0]['arguments']['distance_km'], 0)

    def test_attributes_and_clear_name_fragments(self):
        cases = [
            ('What date is Meadow Valley Half?', 'May 8, 2030'),
            ('How long is the Harbor Dash?', '10k'),
            ('Where is the Harbor Dash?', 'Portland, Oregon'),
            ('What is the distance of the Oakridge one?', '13.1 miles'),
            ('What month is the Bend one in?', 'June 2031 (day TBD)'),
            ('What month is the Island Run?', '2032 (month TBD)'),
            ('What is the date of Prairie Trail?', 'Date TBD'),
        ]
        for question, expected in cases:
            with self.subTest(question=question):
                turn = self.ask(question, [])
                self.assertEqual(turn['route'], 'attribute')
                self.assertIn(expected, turn['content'])
        self.assertIn('Tentative', self.ask('What month is the Bend one in?', [])['content'])

    def test_ambiguous_and_year_disambiguation(self):
        for question in ('What month is the Springfield one in?', 'When is the Annual Turkey Run?'):
            with self.subTest(question=question):
                turn = self.ask(question, [])
                self.assertEqual(turn['route'], 'clarify')
                self.assertIn('Which saved race', turn['content'])
                self.assertFalse(turn['calls'])
        self.ask('What month is the Annual Turkey Run?', [])
        resolved = self.ask('2031')
        self.assertEqual(resolved['route'], 'attribute')
        self.assertIn('November 27, 2031', resolved['content'])
        self.assertEqual(resolved['calls'][0]['arguments']['start_date'], '2031-01-01')
        turn = self.ask('What month is the Annual Turkey Run in 2031?', [])
        self.assertEqual(turn['route'], 'attribute')
        self.assertIn('November 2031', turn['content'])
        self.assertIn('November 27, 2031', turn['content'])
        self.assertEqual(turn['calls'][0]['arguments']['start_date'], '2031-01-01')

    def test_referential_followup_uses_selected_event(self):
        self.ask('What month is the Oakridge one in?', [])
        turn = self.ask('How long is that race?')
        self.assertEqual(turn['route'], 'attribute')
        self.assertIn('13.1 miles', turn['content'])
        self.assertIn('Meadow Valley Half', turn['content'])
        turn = self.ask('Where is it?')
        self.assertIn('Oakridge, Oregon', turn['content'])

    def test_general_question_is_not_assumed_to_be_saved_race(self):
        for question in ('How long is a marathon?', 'What month is Christmas in?',
                         'Where is Japan?', 'Where is Oregon?'):
            with self.subTest(question=question), patch.object(app, 'RACES_FILE', Path(self.temp.name) / 'races.json'):
                self.assertIsNone(app.saved_race_attribute(question, []))

    def test_general_intervening_turn_requires_reference_clarification(self):
        first = self.ask('What month is the Oakridge one in?', [])
        history = self.at.session_state['race_chat_history'] + [
            {'role': 'user', 'content': 'Tell me about Tokyo'},
            {'role': 'assistant', 'content': 'A city.', 'route': 'general', 'calls': []}]
        turn = self.ask('What month is it?', history)
        self.assertEqual(turn['route'], 'clarify')
        self.assertIn('saved race', turn['content'])

# === test_geography_context.py ===
"""General geography vs. saved-race routing, isolated from personal data."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

GEOGRAPHY_CONTEXT_DATA = [
    {'name': 'Bridge City Marathon', 'location': 'San Francisco', 'when': '2030-07-21', 'distance': '26.2'},
    {'name': 'Golden Gate 10K', 'location': 'San Francisco, California', 'when': '2030-01-10', 'distance': '10k'},
    {'name': 'Meadow Half', 'location': 'Solvang, California', 'when': '2030-05-08', 'distance': '13.1'},
    {'name': 'East River Half', 'location': 'New York City, New York', 'when': '2030-05-15', 'distance': '13.1'},
]


class GeographyContextTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        source = Path(__file__).with_name('race_app.py').read_text()
        frozen = ('from datetime import date as _Date\nclass date(_Date):\n'
                  '    @classmethod\n    def today(cls):\n        return cls(2029, 12, 24)')
        (root / 'race_app.py').write_text(source.replace('from datetime import date', frozen, 1))
        (root / 'race_chat_tool_prompt.md').write_text(Path(__file__).with_name('race_chat_tool_prompt.md').read_text())
        (root / 'races.json').write_text(json.dumps(GEOGRAPHY_CONTEXT_DATA))
        self.at = AppTest.from_file(str(root / 'race_app.py'), default_timeout=30).run()

    def tearDown(self):
        self.temp.cleanup()

    def ask(self, question, history=None):
        if history is not None:
            self.at.session_state['race_chat_history'] = history
        with patch('ollama.Client.chat', side_effect=AssertionError('unexpected model call')):
            self.at.chat_input[0].set_value(question).run()
        self.assertFalse(self.at.exception, [e.value for e in self.at.exception])
        self.assertFalse(self.at.error, [e.value for e in self.at.error])
        return self.at.session_state['race_chat_history'][-1]

    def test_places_stay_general_after_specific_event(self):
        cases = [('where is sf', 'San Francisco', 'California'),
                 ('what is sf', 'San Francisco', 'California'),
                 ("Where's SF?", 'San Francisco', 'California'),
                 ('What does SF stand for?', 'San Francisco', 'California'),
                 ('where is NYC', 'New York City', 'New York')]
        for question, name, parent in cases:
            with self.subTest(question=question):
                self.ask('What month is the Solvang one in?', [])
                turn = self.ask(question)
                self.assertEqual(turn['route'], 'general')
                self.assertEqual(turn['calls'], [])
                self.assertIn(name, turn['content'])
                self.assertIn(parent, turn['content'])
                self.assertNotIn('No saved races', turn['content'])

    def test_sf_event_and_unfiltered_list_use_correct_filters(self):
        self.ask('What month is the Solvang one in?', [])
        event = self.ask('where is the SF marathon?')
        self.assertEqual(event['route'], 'attribute')
        self.assertIn('Bridge City Marathon', event['content'])
        self.assertIn('San Francisco', event['content'])
        args = event['calls'][0]['arguments']
        self.assertEqual((args['race_name'], args['location'], args['start_date'], args['end_date']),
                         ('Bridge City Marathon', 'San Francisco', '', ''))
        self.assertEqual([r['name'] for r in event['calls'][0]['result']['matches']], ['Bridge City Marathon'])
        matches = self.ask('what races do I have in SF?')
        self.assertEqual(matches['route'], 'lookup')
        call = matches['calls'][0]
        args = call['arguments']
        self.assertEqual((args['race_name'], args['location'], args['start_date'], args['end_date'], args['distance_km']),
                         ('', 'SF', '', '', 0))
        self.assertEqual({r['name'] for r in call['result']['matches']}, {'Bridge City Marathon', 'Golden Gate 10K'})

    def test_referential_attribute_and_ambiguous_code(self):
        self.ask('What month is the Solvang one in?', [])
        turn = self.ask('where is it?')
        self.assertEqual(turn['route'], 'attribute')
        self.assertIn('Solvang, California', turn['content'])
        self.assertIn('Meadow Half', turn['content'])
        turn = self.ask('what is CA?', [])
        self.assertEqual(turn['route'], 'clarify')
        self.assertIn('ambiguous', turn['content'])
        self.assertFalse(turn['calls'])

# === test_geo_codes.py ===
"""Geographic-code routing, with temporary synthetic saved races only."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import pycountry

STATES = sorted((s for s in pycountry.subdivisions.get(country_code='US') if s.type == 'State'), key=lambda s: s.code)

class CodeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / 'races.json'
        self.file_patch = patch.object(app, 'RACES_FILE', self.path)
        self.file_patch.start()
        self.model_patch = patch.object(app.local, 'chat', side_effect=AssertionError('unexpected model call'))
        self.model_patch.start()

    def tearDown(self):
        self.model_patch.stop()
        self.file_patch.stop()
        self.temp.cleanup()

    def save(self, rows):
        self.path.write_text(json.dumps(rows))

    def query(self, q, history=None):
        plan = app.route_question(q, history or [])
        if plan['route'] != 'lookup':
            return plan, set()
        args = {k: plan.get(k, v) for k, v in app.FILTERS.items() if k != 'next_only'}
        return plan, {r['name'] for r in app.find_races(**args)['matches']}

    def test_all_50_states_and_district(self):
        self.assertEqual(len(STATES), 50)
        self.save([{'name': s.code, 'location': 'Town' + s.code[-2:] + ', ' + s.name + ', United States'} for s in STATES] +
                  [{'name': 'District', 'location': 'Washington, District of Columbia, United States'}])
        for state in STATES:
            code = state.code[-2:]
            with self.subTest(code=code):
                for q in (f'races in {code}, USA', f'races in {state.name}, USA', f'{code} race'):
                    plan, names = self.query(q)
                    self.assertEqual(plan['route'], 'lookup', (q, plan))
                    self.assertEqual(names, {state.code}, (q, plan))
        _, names = self.query('DC races')
        self.assertEqual(names, {'District'})
        _, names = self.query('Washington DC races')
        self.assertEqual(names, {'District'})
        self.assertNotIn('US-WA', names)

    def test_country_names_codes_and_inferred_country(self):
        self.save([{'name': 'Explicit USA', 'location': 'Denver, Colorado, United States'},
                   {'name': 'No saved country', 'location': 'Chicago, Illinois'},
                   {'name': 'Japan', 'location': 'Tokyo, Japan'}])
        for country, expected in [('United States', {'Explicit USA', 'No saved country'}), ('Japan', {'Japan'}), ('France', set())]:
            item = pycountry.countries.get(name=country)
            for spelling in (item.name, item.alpha_2, item.alpha_3):
                with self.subTest(spelling=spelling):
                    plan, names = self.query(f'{spelling} races')
                    self.assertEqual(plan['route'], 'lookup', plan)
                    self.assertEqual(names, expected)
        self.assertEqual(self.query('U.S.A. races')[1], {'Explicit USA', 'No saved country'})

    def test_country_inference_uses_locations_not_event_names(self):
        self.save([{'name': 'City only', 'location': 'San Francisco'},
                   {'name': 'City and state', 'location': 'San Francisco, California'},
                   {'name': 'Austin International Half', 'location': 'Austin, Texas'},
                   {'name': 'French event', 'location': 'Paris, France'},
                   {'name': 'Texas event', 'location': 'Paris, Texas'},
                   {'name': 'Ambiguous Paris', 'location': 'Paris'},
                   {'name': 'Ambiguous London', 'location': 'London'},
                   {'name': 'Country field wins', 'location': 'Chicago, Illinois', 'country': 'Canada'},
                   {'name': 'Unrecognized place', 'location': 'Unfindable Place'},
                   {'name': 'Cross-border options', 'location_options': ['Austin, Texas', 'Paris, France']},
                   {'name': 'Kyoto city', 'location': 'Kyoto'}])
        expected = {'City only', 'City and state', 'Austin International Half', 'Texas event'}
        for spelling in ('US', 'USA', 'United States'):
            with self.subTest(country=spelling):
                plan, names = self.query(spelling + ' races')
                self.assertEqual(plan['route'], 'lookup')
                self.assertEqual(names, expected)
        self.assertEqual(self.query('Canada races')[1], {'Country field wins'})
        self.assertEqual(self.query('France races')[1], {'French event'})
        self.assertEqual(self.query('JP races')[1], {'Kyoto city'})
        self.assertEqual(self.query('JPN races')[1], {'Kyoto city'})
        self.save([{'name': 'City only', 'location': 'San Francisco'},
                   {'name': 'US place', 'location': 'San Francisco, California'},
                   {'name': 'Mexico place', 'location': 'San Francisco, Mexico'}])
        self.assertEqual(self.query('US races')[1], {'US place'})
        self.assertEqual(self.query('MEX races')[1], {'Mexico place'})

    def test_ambiguous_and_qualified_collisions(self):
        self.save([{'name': 'Minnesota event', 'location': 'Minnesota'},
                   {'name': 'Mongolia event', 'location': 'Mongolia'},
                   {'name': 'California event', 'location': 'California'},
                   {'name': 'Canada event', 'location': 'Canada'}])
        for code, first, second in [('MN', 'Minnesota', 'Mongolia'), ('CA', 'California', 'Canada')]:
            plan, _ = self.query(code + ' race')
            self.assertEqual(plan['route'], 'clarify')
            self.assertIn(first, plan['message'])
            self.assertIn(second, plan['message'])
        for q, wanted in [('races in MN, USA', 'Minnesota event'), ('races in MN, Mongolia', 'Mongolia event'),
                          ('races in CA, USA', 'California event'), ('races in CA, Canada', 'Canada event')]:
            with self.subTest(q=q):
                plan, names = self.query(q)
                self.assertEqual(plan['route'], 'lookup', plan)
                self.assertEqual(names, {wanted}, (q, plan))
        self.save([{'name': 'Minnesota event', 'location': 'Minnesota'}])
        plan, names = self.query('MN race')
        self.assertEqual(names, {'Minnesota event'})
        self.save([])
        plan, _ = self.query('MN race')
        self.assertEqual(plan['route'], 'clarify')
        self.assertIn('Minnesota', plan['message'])
        self.assertIn('Mongolia', plan['message'])
        plan, _ = self.query('what is CA?')
        self.assertEqual(plan['route'], 'clarify')
        self.assertIn('Canada', plan['message'])
        self.assertIn('California', plan['message'])

    def test_airport_city_initials_and_dotted_forms(self):
        self.save([{'name': 'SF', 'location': 'San Francisco, California'},
                   {'name': 'NYC', 'location': 'New York City, New York'},
                   {'name': 'Newark', 'location': 'Newark, New Jersey'},
                   {'name': 'Tokyo', 'location': 'Tokyo, Japan'}])
        for code, expected in [('SFO', 'SF'), ('SF', 'SF'), ('S.F.', 'SF'),
                               ('JFK', 'NYC'), ('J.F.K.', 'NYC'), ('NYC', 'NYC'),
                               ('EWR', 'Newark'), ('NRT', 'Tokyo'), ('HND', 'Tokyo')]:
            with self.subTest(code=code):
                plan, names = self.query(code + ' races')
                self.assertEqual(plan['route'], 'lookup', plan)
                self.assertEqual(names, {expected}, (code, plan))

    def test_clean_scope_why_and_ordinary_chat(self):
        self.save([{'name': 'Minnesota event', 'location': 'Minnesota'}])
        history = [{'role': 'assistant', 'route': 'lookup', 'content': 'April races', 'next_only': False,
                    'calls': [{'tool': 'find_races', 'arguments': {'race_name': 'old', 'location': 'Hawaii',
                              'start_date': '2027-04-01', 'end_date': '2027-04-30'}}]}]
        for q in ('MN race', 'Minnesota race'):
            plan, names = self.query(q, history)
            self.assertEqual(names, {'Minnesota event'})
            self.assertEqual((plan['race_name'], plan['start_date'], plan['end_date']), ('', '', ''))
        plan, _ = self.query('why is the race in MN', history)
        self.assertEqual(plan['route'], 'clarify')
        self.assertIn('why', plan['message'])
        self.model_patch.stop()
        with patch.object(app.local, 'chat', return_value=SimpleNamespace(message=SimpleNamespace(content='{"route":"general"}'))):
            for q in ('Hi', 'HI!', 'Hello', 'Hi, how are you?'):
                self.assertEqual(app.route_question(q, history)['route'], 'general')
        self.model_patch.start()

# === test_saved_sets.py ===
"""Saved-set, monthly, relationship and arbitrary-record regressions."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

SAVED_SETS_DATA = [
    {'name': 'Island Half', 'location': 'Honolulu, Hawaii', 'when': '2027-04-11', 'distance': '13.1',
     'travel': {'hotel': 'Harbor Inn'}, 'registration_code': 'entry-42', 'url': 'https://example.org/island'},
    {'name': 'Bridge Half', 'location': 'Brooklyn, New York', 'when': '2027-04-25', 'distance': '13.1'},
    {'name': 'Winter Run', 'location': 'Valley, California', 'year': 2027, 'distance': '5k'},
    {'name': 'Prairie Half', 'location': 'Champaign, Illinois', 'when': '2028-04-23', 'distance': '13.1'},
    {'name': 'Twin Marathon', 'location': 'Saint Paul, Minnesota', 'when': '2028-10-01', 'distance': '26.2'},
    {'name': 'Lake Marathon', 'location': 'Chicago, Illinois', 'when': '2028-10', 'distance': '26.2',
     'note': 'Option alongside Twin Marathon'},
    {'name': 'Early Run', 'location': 'Eugene, Oregon', 'when': '2027-01-10', 'distance': '10k'},
]

class SavedSetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        source = Path(__file__).with_name('race_app.py').read_text()
        frozen = ('from datetime import date as _Date\nclass date(_Date):\n'
                  '    @classmethod\n    def today(cls):\n        return cls(2026, 12, 24)')
        (root / 'race_app.py').write_text(source.replace('from datetime import date', frozen, 1))
        (root / 'race_chat_tool_prompt.md').write_text(Path(__file__).with_name('race_chat_tool_prompt.md').read_text())
        (root / 'races.json').write_text(json.dumps(SAVED_SETS_DATA))
        self.at = AppTest.from_file(str(root / 'race_app.py'), default_timeout=30).run()

    def tearDown(self):
        self.temp.cleanup()

    def ask(self, text, reset=False):
        if reset:
            self.at.session_state['race_chat_history'] = []
        with patch('ollama.Client.chat', side_effect=AssertionError('Unexpected model call')):
            self.at.chat_input[0].set_value(text).run()
        self.assertFalse(self.at.exception, [e.value for e in self.at.exception])
        self.assertFalse(self.at.error, [e.value for e in self.at.error])
        return self.at.session_state['race_chat_history'][-1]

    def test_month_variants_and_rollover(self):
        for q in ('what are my april races', 'show races in April', 'list my races in Apr 2027'):
            with self.subTest(q=q):
                turn = self.ask(q, True)
                self.assertEqual(turn['route'], 'lookup')
                args = turn['calls'][0]['arguments']
                self.assertEqual((args['race_name'], args['start_date'], args['end_date']), ('', '2027-04-01', '2027-04-30'))
                self.assertIn('Island Half', turn['content'])
                self.assertIn('Bridge Half', turn['content'])
                self.assertNotIn('Prairie Half', turn['content'])
                self.assertIn('May also fall', turn['content'])
                self.assertIn('Winter Run', turn['content'])
        turn = self.ask('how many races in April 2028', True)
        self.assertIn('1 saved race has dates in April 2028', turn['content'])
        self.assertEqual(turn['calls'][0]['arguments']['start_date'], '2028-04-01')
        turn = self.ask('how many races in January', True)
        self.assertEqual(turn['calls'][0]['arguments']['start_date'], '2027-01-01')

    def test_explicit_and_referential_locations(self):
        for q in ('Where are my April races?', 'Where do my April races take place?',
                  'What are the locations of my races in April?', 'Where are my races in April 2027?'):
            with self.subTest(q=q):
                turn = self.ask(q, True)
                self.assertEqual(turn['route'], 'lookup')
                self.assertIn('Island Half', turn['content'])
                self.assertIn('Honolulu, Hawaii', turn['content'])
                self.assertIn('Bridge Half', turn['content'])
                self.assertIn('Brooklyn, New York', turn['content'])
                self.assertIn('May also fall', turn['content'])
                self.assertNotIn('Prairie Half', turn['content'])
                self.assertEqual(turn['calls'][0]['arguments']['race_name'], '')
        listing = self.ask('what are my april races', True)
        turn = self.ask('Where are they?')
        self.assertEqual(turn['route'], 'record_answer')
        self.assertIn('Honolulu, Hawaii', turn['content'])
        self.assertIn('Brooklyn, New York', turn['content'])
        self.assertIn('May also fall', turn['content'])
        self.assertEqual(turn['calls'][0]['result']['matches'], listing['calls'][0]['result']['matches'])
        self.ask('when is my next race', True)
        turn = self.ask('Where are they?')
        self.assertIn('Early Run', turn['content'])
        self.assertNotIn('Island Half', turn['content'])

    def test_location_scope_and_reference_across_sets(self):
        turn = self.ask('Where are my races in California?', True)
        self.assertIn('Winter Run', turn['content'])
        self.assertNotIn('Bridge Half', turn['content'])
        self.ask('how many half marathons in California from April through June 2027', True)
        follow = self.ask('Where are those races?')
        self.assertIn('No saved races match', follow['content'])
        self.ask('show races in April 2028', True)
        follow = self.ask('Where do they take place?')
        self.assertIn('Prairie Half', follow['content'])
        self.assertNotIn('Island Half', follow['content'])

    def test_alternatives_and_fresh_month(self):
        for q, expected in [('alternate to Twin Marathon 2028', 'Lake Marathon'),
                            ('alternate to Lake Marathon', 'Twin Marathon')]:
            with self.subTest(q=q):
                turn = self.ask(q, True)
                self.assertEqual(turn['route'], 'alternatives')
                self.assertIn(expected, turn['content'])
                self.assertIn('Option alongside', turn['content'])
        turn = self.ask('alternative to Island Half', True)
        self.assertIn('No alternate is recorded', turn['content'])
        self.ask('alternate to Twin Marathon 2028', True)
        turn = self.ask('what are my april races')
        self.assertEqual(turn['calls'][0]['arguments']['race_name'], '')
        self.assertEqual(turn['calls'][0]['arguments']['start_date'], '2027-04-01')
        self.assertIn('Island Half', turn['content'])

    def test_arbitrary_saved_fields_and_missing(self):
        for q, expected in [('What is the registration code for Island Half?', 'entry-42'),
                            ('What is the hotel for Island Half?', 'Harbor Inn'),
                            ('What is the website for Island Half?', 'https://example.org/island')]:
            with self.subTest(q=q):
                turn = self.ask(q, True)
                self.assertEqual(turn['route'], 'record_answer')
                self.assertIn(expected, turn['content'])
        turn = self.ask('What is the registration code for Bridge Half?', True)
        self.assertIn('not saved', turn['content'])

# The original baseline loaded these four chronology checks twice: directly and
# via test_counts_ranges. Keep the second execution for baseline parity.
class ImportedChronologyBaselineTests(ChronologicalConversationTests):
    pass


if __name__ == "__main__":
    unittest.main()
