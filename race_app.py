import calendar
import json
import re
from datetime import date
from pathlib import Path
from urllib.parse import urlparse

import streamlit as st
from ollama import Client

st.markdown('''
<style>
[data-testid="stChatMessageAvatarUser"],
[data-testid="stChatMessageAvatarAssistant"] {
    background-color: #B51663 !important;
    color: white !important;
}
</style>
''', unsafe_allow_html=True)

RACES_FILE = Path(__file__).with_name('races.json')
MODEL = 'gemma4:e2b'
MARATHON_KM = 42.195
HALF_KM = 21.0975
local = Client(host='http://127.0.0.1:11434', timeout=60)


def load_races():
    if not RACES_FILE.exists():
        return []
    races = json.loads(RACES_FILE.read_text(encoding='utf-8'))
    if not isinstance(races, list) or any(not isinstance(r, dict) for r in races):
        raise ValueError('races.json must contain a list of race objects.')
    return races


def save_races(races):
    temp = RACES_FILE.with_suffix('.json.tmp')
    temp.write_text(json.dumps(races, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temp.replace(RACES_FILE)


def normalize_distance(label):
    aliases = {
        'half': '13.1',
        'half marathon': '13.1',
        'marathon': '26.2',
        'full marathon': '26.2',
    }
    parts = re.split(r'\s+or\s+|\s*/\s*', str(label).strip(), flags=re.IGNORECASE)
    cleaned = []
    for part in parts:
        part = ' '.join(part.split())
        key = part.casefold().replace('-', ' ')
        cleaned.append(aliases.get(key, part))
    return ' or '.join(cleaned)


def distance_values(label):
    values = []
    for part in normalize_distance(label).casefold().split(' or '):
        match = re.fullmatch(r'(\d+(?:\.\d+)?)\s*(km|k|kilometers?|mi|miles?)?', part)
        if not match:
            return []
        value = float(match[1])
        if not 0 < value < float('inf'):
            return []
        if match[2] in ('k', 'km', 'kilometer', 'kilometers'):
            values.append(value)
        elif value in (13.1, 13.11):
            values.append(HALF_KM)
        elif value in (26.2, 26.22):
            values.append(MARATHON_KM)
        else:
            values.append(value * 1.609344)
    return values



def date_window(label):
    try:
        if re.fullmatch(r'\d{4}', label):
            year = int(label)
            return date(year, 1, 1), date(year, 12, 31)
        if re.fullmatch(r'\d{4}-\d{2}', label):
            year, month = map(int, label.split('-'))
            return date(year, month, 1), date(year, month, calendar.monthrange(year, month)[1])
        if re.fullmatch(r'\d{4}-\d{2}-\d{2}', label):
            day = date.fromisoformat(label)
            return day, day
    except ValueError:
        pass
    return None


def dates_for(race):
    labels = race.get('when_options') or [race.get('when') or race.get('date') or race.get('year')]
    return [(str(label), window) for label in labels if label
            if (window := date_window(str(label)))]


def place_for(race):
    return (race.get('location') or ' or '.join(race.get('location_options') or [])
            or ', '.join(str(race[k]) for k in ('city', 'region', 'country') if race.get(k)))


def km_for(race):
    if 'distance' in race:
        return distance_values(race['distance'])
    if race.get('distance_km') is not None:
        return [float(race['distance_km'])]
    return [float(km) for km in race.get('distance_options_km', [])]


def distance_label(race):
    return str(race.get('distance') or ' or '.join(f'{km:g} km' for km in km_for(race)) or '')


def race_date_key(labels):
    ranked = []
    for label in labels:
        window = date_window(label)
        if window:
            ranked.append(({10: 0, 7: 1, 4: 2}[len(label)], window[0]))
    return min(ranked, default=(3, date.max))


def sort_key(race):
    return race_date_key(label for label, _ in dates_for(race))


def find_races(location='', start_date='', end_date='', distance_km=0, ultra_only=False):
    start = date.fromisoformat(start_date) if start_date else date.min
    end = date.fromisoformat(end_date) if end_date else date.max
    if start > end:
        raise ValueError('Start date must be on or before end date.')
    tokens = set(re.findall(r'\w+', location.casefold()))
    matches = []
    for race in load_races():
        place = place_for(race)
        if not tokens.issubset(re.findall(r'\w+', place.casefold())):
            continue
        windows = dates_for(race)
        if start_date or end_date:
            windows = [(label, span) for label, span in windows if span[0] <= end and span[1] >= start]
            if not windows:
                continue
        if ultra_only or distance_km:
            if not any((not ultra_only or km > MARATHON_KM) and
                       (not distance_km or abs(km - distance_km) < 0.05) for km in km_for(race)):
                continue
        matches.append({'name': race.get('name', 'Unnamed race'), 'location': place,
                        'dates': [label for label, _ in windows], 'distance': distance_label(race),
                        'note': race.get('note') or '', 'url': race.get('url') or ''})
    return {'matches': sorted(matches, key=lambda race: race_date_key(race['dates']))}


def readable_date(label):
    day = date_window(label)[0]
    if len(label) == 10:
        return f'{day:%B} {day.day}, {day.year}'
    if len(label) == 7:
        return f'{day:%B %Y} (day TBD)'
    return f'{day.year} (date TBD)'


def readable_distance(label):
    parts = re.split(r'\s+or\s+|\s*/\s*', label.strip())
    return ' or '.join(f'{part} miles' if re.fullmatch(r'\d+(?:\.\d+)?', part) else part
                       for part in parts if part)


def format_race(race):
    dates = ' or '.join(readable_date(label) for label in race['dates']) or 'Date TBD'
    details = ' · '.join(filter(None, [dates, race['location'], readable_distance(race['distance'])]))
    return f"**{race['name']}**: {details}" + (f"\n\n{race['note']}" if race['note'] else '')


def show_calls(calls):
    if calls:
        with st.expander('Tool calls'):
            st.json(calls)


DISTANCES = {'half': HALF_KM, 'half marathon': HALF_KM, 'marathon': MARATHON_KM,
             '5k': 5, '8k': 8, '10k': 10, '12k': 12, '15k': 15}
FILTERS = {'location': '', 'start_date': '', 'end_date': '', 'distance_km': 0,
           'ultra_only': False, 'next_only': False}


def route_question(question, history):
    today = date.today().isoformat()
    plain = ' '.join(re.sub(r'[^\w\s]', '', question.casefold()).split())
    if re.search(r'\b(?:search the web|look online|look it up online|verify online|web search)\b', plain):
        return {'route': 'live'}
    if re.match(r'^(?:how (?:long|far) is (?:a|an)|what is the distance of (?:a|an))\b', plain):
        return {'route': 'general'}
    kind = '|'.join([*sorted(DISTANCES, key=len, reverse=True), 'ultra', 'race'])
    prefix = r'(?:(?:when is|whens|what is|whats) )?(?:the |my )?next '
    match = re.fullmatch(prefix + rf'({kind})(?: when)?', plain)
    location = ''
    if not match:
        nyc = r'(?:new york city|nyc)'
        match = (re.fullmatch(prefix + rf'{nyc} ({kind})', plain)
                 or re.fullmatch(prefix + rf'({kind}) (?:in )?{nyc}', plain))
        if match:
            location = 'New York City'
    if match:
        return {**FILTERS, 'route': 'lookup', 'location': location, 'start_date': today,
                'distance_km': DISTANCES.get(match[1], 0), 'ultra_only': match[1] == 'ultra',
                'next_only': True}

    fields = {
        'route': {'type': 'string', 'enum': ['general', 'lookup', 'live']},
        'location': {'type': 'string'}, 'start_date': {'type': 'string'}, 'end_date': {'type': 'string'},
        'distance_km': {'type': 'number', 'minimum': 0},
        'ultra_only': {'type': 'boolean'}, 'next_only': {'type': 'boolean'},
    }
    prompt = (
        f'Today is {today}. Classify the latest message. '
        'GENERAL: any ordinary knowledge question, even unrelated to running. '
        'LOOKUP: questions asking for events from the user’s saved race list, including clear follow-ups. '
        'LIVE: an explicit request to search the web or verify live listings. '
        'For LOOKUP extract every requested filter. Carry filters over only on clear follow-ups. '
        'Use full place names; NYC means New York City. Half marathon is 21.0975 km; marathon is 42.195 km. '
        'Use zero for any distance and ultra_only for ultras. '
        'Use ISO YYYY-MM-DD dates or blank. A year spans January 1 to December 31. '
        'For next or upcoming start from today unless a later bound was asked for. '
        'Set next_only true for a single next race. If no location is asked for, leave it blank. '
        'For other routes use blank strings, zero, and false for filters.'
    )
    messages = [{'role': 'system', 'content': prompt}]
    messages.extend({'role': t['role'], 'content': t['content']} for t in history[-8:])
    messages.append({'role': 'user', 'content': question})
    result = local.chat(model=MODEL, messages=messages,
                        format={'type': 'object', 'properties': fields, 'required': list(fields)},
                        options={'temperature': 0})
    try:
        plan = json.loads(result.message.content or '')
        if not isinstance(plan, dict) or plan.get('route') not in ('general', 'lookup', 'live'):
            raise ValueError('Invalid route')
        if plan['route'] != 'lookup':
            return plan
        for key in ('location', 'start_date', 'end_date'):
            plan[key] = plan[key].strip()
        for key in ('start_date', 'end_date'):
            if plan[key]:
                plan[key] = date.fromisoformat(plan[key]).isoformat()
        if re.search(r'\bnext\b', plain):
            plan['next_only'] = True
            plan['start_date'] = max(plan['start_date'], today)
        if not any(plan.get(key) for key in FILTERS) and not re.search(r'\b(?:all|list)\b', plain):
            return {'route': 'clarify'}
        return plan
    except (ValueError, KeyError, TypeError, AttributeError):
        if re.search(r'\b(?:next|upcoming|saved|when|find|list)\b.*\b(?:races?|marathons?|half|ultra|\d+k)\b', plain):
            return {'route': 'clarify'}
        return {'route': 'general'}


def answer_general(question, history):
    messages = [{'role': 'system', 'content': (
        'Answer general questions briefly in plain language. You are offline. '
        'You cannot see the saved race list on this path. If asked for a saved race or an event date, '
        'do not guess; ask the user to rephrase as a lookup for their saved races.'
    )}]
    messages.extend({'role': t['role'], 'content': t['content']} for t in history[-8:])
    messages.append({'role': 'user', 'content': question})
    result = local.chat(model=MODEL, messages=messages, options={'temperature': 0})
    return (result.message.content or '').strip() or 'Gemma returned an empty answer. Please try again.'


st.title('Find your next race')
st.caption('Search your saved races with Gemma 4 E2B running locally through Ollama.')
my_races, race_chat = st.tabs(['My Races', 'Race Chat'])

def race_form(key, race=None):
    editing = race is not None
    original = race or {}
    old_date = ' or '.join(label for label, _ in dates_for(original))
    old_location = place_for(original)
    old_distance = distance_label(original)
    with st.form(key):
        name = st.text_input('Race name', value=original.get('name') or '').strip()
        name_error = st.empty()
        left, right = st.columns(2)
        with left:
            when = st.text_input('Date (optional)', value=old_date,
                                 placeholder='YYYY-MM-DD, YYYY-MM, or YYYY').strip()
            date_error = st.empty()
            location = st.text_input('Location', value=old_location,
                                     placeholder='City, state, or country').strip()
            location_error = st.empty()
        with right:
            distance = st.text_input('Distance', value=old_distance,
                                     placeholder='Half, 13.1 miles, 10K, or 12K or 15K').strip()
            distance_error = st.empty()
            url = st.text_input('Organizer website (optional)', value=original.get('url') or '').strip()
            url_error = st.empty()
        note = st.text_input('Note (optional)', value=original.get('note') or '').strip()
        submitted = st.form_submit_button('Save changes' if editing else 'Add race')
    if not submitted:
        return None

    valid = True
    labels = re.split(r'\s+or\s+', when, flags=re.IGNORECASE) if when else []
    if not name:
        name_error.error('Enter the race name.')
        valid = False
    if not location:
        location_error.error('Enter a location.')
        valid = False
    if any(not date_window(label) for label in labels):
        date_error.error('Use YYYY-MM-DD, YYYY-MM, or YYYY. Separate alternatives with or.')
        valid = False
    if not distance_values(distance):
        distance_error.error('Enter Half, Marathon, or a distance like 13.1 mi or 10K. For an ultra, enter its actual distance.')
        valid = False
    if url:
        try:
            link = urlparse(url)
            domain = r'(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}'
            valid_url = (link.scheme in ('http', 'https')
                         and not any(ch.isspace() for ch in url)
                         and link.username is None and link.password is None
                         and re.fullmatch(domain, link.hostname or '', flags=re.IGNORECASE) is not None)
            _ = link.port
        except ValueError:
            valid_url = False
        if not valid_url:
            url_error.error('Enter a full website address with a domain, or leave it blank.')
            valid = False
    if not valid:
        return None

    updated = dict(original)
    updated['name'] = name
    if not editing or location != old_location:
        for field in ('location_options', 'city', 'region', 'country'):
            updated.pop(field, None)
        updated['location'] = location
    if not editing or when != old_date:
        for field in ('when', 'when_options', 'date', 'year'):
            updated.pop(field, None)
        if len(labels) == 1:
            updated['when'] = labels[0]
        elif labels:
            updated['when_options'] = labels
    if not editing or distance != old_distance:
        for field in ('distance_km', 'distance_options_km'):
            updated.pop(field, None)
        updated['distance'] = normalize_distance(distance)
    for field, value in (('url', url), ('note', note)):
        if value:
            updated[field] = value
        else:
            updated.pop(field, None)
    return updated


def commit_race_list(before, after, message):
    if load_races() != before:
        st.error('The race list changed. Refresh and select the race again.')
        return
    save_races(after)
    st.session_state['race_list_message'] = message
    st.rerun()


def saved_date_text(race):
    return ' or '.join(readable_date(label) for label, _ in dates_for(race)) or 'Date TBD'


with my_races:
    try:
        races = load_races()
        revision = str(hash(json.dumps(races, sort_keys=True)))
        message = st.session_state.pop('race_list_message', None)
        if message:
            st.success(message)

        st.subheader('Add a race')
        new_race = race_form('add_race_' + revision)
        if new_race is not None:
            if new_race in races:
                st.info('That race is already saved.')
            else:
                commit_race_list(races, races + [new_race], 'Race added.')

        ordered = sorted(range(len(races)), key=lambda i: sort_key(races[i]))
        st.subheader(f'Saved races ({len(races)})')
        if ordered:
            def race_option(i):
                race = races[i]
                return f"{race.get('name', 'Unnamed race')} | {saved_date_text(race)} | {place_for(race)}"

            selected = st.selectbox('Select a race to edit or delete', ordered, index=None,
                                    format_func=race_option, key='manage_race_' + revision)
            if selected is not None:
                race = races[selected]
                key = f'{revision}_{selected}'
                with st.expander('Edit race'):
                    updated = race_form('edit_race_' + key, race)
                    if updated is not None:
                        if updated == race:
                            st.info('No changes to save.')
                        else:
                            after = races.copy()
                            after[selected] = updated
                            commit_race_list(races, after, 'Race updated.')
                with st.expander('Delete race'):
                    st.write(f"{race.get('name', 'Unnamed race')} | {saved_date_text(race)}")
                    with st.form('delete_race_' + key):
                        confirm = st.checkbox('I want to remove this race from my saved list.')
                        delete = st.form_submit_button('Delete this race')
                    if delete:
                        if confirm:
                            after = races[:selected] + races[selected + 1:]
                            commit_race_list(races, after, 'Race deleted.')
                        else:
                            st.warning('Check the confirmation box before deleting.')

        for i in ordered:
            race = races[i]
            st.write(race.get('name', 'Unnamed race'))
            km = km_for(race)
            category = ' · Ultra' if km and all(value > MARATHON_KM for value in km) else ''
            distance_text = readable_distance(normalize_distance(distance_label(race))) or 'Distance TBD'
            st.caption(' · '.join(filter(None, [saved_date_text(race), place_for(race), distance_text + category])))
            if race.get('note'):
                st.caption(race['note'])
            if race.get('url'):
                st.link_button('Organizer website', race['url'])
    except (OSError, ValueError, TypeError) as exc:
        st.error(f'Could not load or save the race list: {exc}')

with race_chat:
    history = st.session_state.setdefault('race_chat_history', [])
    for turn in history:
        with st.chat_message(turn['role']):
            st.markdown(turn['content'])
            show_calls(turn.get('calls'))

    question = st.chat_input('Try: How long is a marathon? Or: When is my next marathon?')
    if question:
        with st.chat_message('user'):
            st.write(question)
        with st.chat_message('assistant'):
            try:
                calls = []
                with st.spinner('Thinking...'):
                    plan = route_question(question, history)
                    if plan['route'] == 'general':
                        answer = answer_general(question, history)
                    elif plan['route'] == 'live':
                        answer = 'Race Chat is offline. It can search saved races but cannot verify live listings.'
                    elif plan['route'] == 'clarify':
                        answer = 'Which location, date range, or race distance should I look for?'
                    else:
                        args = {key: plan.get(key, FILTERS[key]) for key in FILTERS if key != 'next_only'}
                        result = find_races(**args)
                        calls.append({'tool': 'find_races', 'arguments': args, 'result': result})
                        matches = result['matches']
                        if not matches:
                            answer = 'I couldn’t find a matching race in your saved list. I only search races you’ve added, so I can’t check upcoming events online.'
                        else:
                            if plan.get('next_only'):
                                matches = matches[:1]
                            answer = '\n\n'.join(format_race(race) for race in matches)
                st.markdown(answer)
                show_calls(calls)
                history.extend([{'role': 'user', 'content': question},
                                {'role': 'assistant', 'content': answer, 'calls': calls}])
            except Exception as exc:
                st.error(f'Local race chat could not finish: {exc}')
