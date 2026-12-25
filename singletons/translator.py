# -*- coding: utf-8 -*-

import re
import requests
from collections import Counter, namedtuple
from typing import List

from singletons.config import config
from singletons.interface import interface
from singletons.languages import languages


Response = namedtuple('Response', 'status_code text')

GEMINI_MODEL = 'gemini-3.6-flash'
GEMINI_API_URL = f'https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent'
SIMS4_TOKEN_PATTERN = re.compile(r'\{[^{}]+\}|<[^>]+>')


class Translator:

    @property
    def engines(self) -> List[str]:
        return ['Gemini', 'MyMemory']

    @property
    def available(self) -> bool:
        return len(self.engines) > 0

    @staticmethod
    def extract_placeholders(text):
        extracted_items = []

        def save_and_replace_pattern(match):
            extracted_items.append(match.group(0))
            return f"({len(extracted_items) - 1})"

        modified_text = re.sub(r'{[A-Za-z]?\d+\.[^{}]+}|<[^>]+>', save_and_replace_pattern, text)
        return modified_text, extracted_items

    @staticmethod
    def insert_placeholders(text, placeholders):
        for i, placeholder in enumerate(placeholders):
            text = text.replace(f"({i})", placeholder)

        text = re.sub(r'(<[^/][^>]+>)\s+', r'\1', text)
        text = re.sub(r'\s+(</[^>]+>)', r'\1', text)

        return text

    @staticmethod
    def validate_preserved_tokens(source_text: str, translated_text: str) -> List[str]:
        source_tokens = Counter(SIMS4_TOKEN_PATTERN.findall(source_text))
        translated_tokens = Counter(SIMS4_TOKEN_PATTERN.findall(translated_text))
        missing = []
        for token, count in source_tokens.items():
            if translated_tokens.get(token, 0) < count:
                missing.append(token)
        return missing

    def translate(self, engine: str, text: str) -> Response:
        if not text or not text.strip():
            return Response(200, text)

        engine_name = (engine or 'Gemini').strip().lower()

        if engine_name == 'mymemory':
            modified_text, placeholders = self.extract_placeholders(text)
            modified_text = modified_text.replace('\\n', '\n')
            response = Translator.__mymemory(modified_text)
            if response.status_code != 200:
                return response

            translated_text = response.text.replace('\n', '\\n')
            translated_text = self.insert_placeholders(translated_text, placeholders)
            return Response(response.status_code, translated_text)

        normalized_text = text.replace('\\n', '\n')
        response = Translator.__gemini(normalized_text)
        if response.status_code != 200:
            return response

        translated_text = response.text
        if not normalized_text.endswith('\n'):
            translated_text = translated_text.rstrip('\r\n')
        translated_text = translated_text.replace('\n', '\\n')

        missing_tokens = self.validate_preserved_tokens(text, translated_text)
        if missing_tokens:
            return Response(
                422,
                interface.text(
                    'Errors',
                    'Translation altered or omitted placeholders/tags: {}'
                ).format(', '.join(missing_tokens))
            )

        return Response(response.status_code, translated_text)

    @staticmethod
    def __gemini(text: str) -> Response:
        api_key = (config.value('api', 'gemini_key') or '').strip()
        if not api_key:
            return Response(
                401,
                interface.text(
                    'Errors',
                    'Gemini API key is not set. Please enter your API key in Options > General.'
                )
            )

        src = languages.source
        dst = languages.destination
        if not dst:
            return Response(404, interface.text('Errors', 'Language code not found!'))

        src_label = f'{src.locale} ({src.google})' if src and src.google else (src.locale if src else 'auto-detected language')
        dst_label = f'{dst.locale} ({dst.google})' if dst.google else dst.locale

        system_prompt = (
            'You are a professional translator for The Sims 4 game mods.\n'
            f'Translate the user text from {src_label} to {dst_label}.\n'
            'Follow these rules strictly:\n'
            '1. Return ONLY the translated text without any explanations, notes, quotes, or markdown formatting.\n'
            '2. Preserve ALL Sims 4 placeholders and tokens EXACTLY as written, without translating, modifying, '
            'reordering, or omitting them (for example: {0.SimFirstName}, {M0.he}{F0.she}, {0.ObjectName}, or any {...} expression).\n'
            '3. Preserve ALL HTML/XML tags (for example: <font ...>, </font>, <b>, </b>) and escape sequences '
            '(for example: \\x0a, \\x0d, \\n) EXACTLY as written.\n'
            '4. Keep the exact same number of lines and line-break structure as the input text.'
        )

        payload = {
            'systemInstruction': {
                'parts': [{'text': system_prompt}]
            },
            'contents': [
                {
                    'role': 'user',
                    'parts': [{'text': text}]
                }
            ],
            'generationConfig': {
                'temperature': 0.2
            }
        }

        headers = {
            'Content-Type': 'application/json',
            'x-goog-api-key': api_key
        }

        try:
            resp = requests.post(
                GEMINI_API_URL,
                json=payload,
                headers=headers,
                timeout=30
            )
        except requests.exceptions.Timeout:
            return Response(408, interface.text('Errors', 'Gemini API request timed out. Please try again.'))
        except requests.exceptions.ConnectionError:
            return Response(503, interface.text('Errors', 'Network connection error while calling Gemini API.'))
        except requests.exceptions.RequestException as e:
            return Response(500, interface.text('Errors', 'Network error: {}').format(str(e)))
        except Exception as e:
            return Response(500, str(e))

        if resp.status_code == 200:
            try:
                data = resp.json()
                candidates = data.get('candidates') or []
                if not candidates:
                    block_reason = data.get('promptFeedback', {}).get('blockReason')
                    if block_reason:
                        return Response(422, interface.text('Errors', 'Gemini blocked the request: {}').format(block_reason))
                    return Response(500, interface.text('Errors', 'Gemini API returned an empty response.'))

                parts = candidates[0].get('content', {}).get('parts') or []
                translated_text = ''.join(part.get('text', '') for part in parts if isinstance(part, dict))
                if not translated_text:
                    return Response(500, interface.text('Errors', 'Gemini API returned an empty response.'))

                return Response(200, translated_text)
            except (ValueError, KeyError, IndexError, TypeError) as e:
                return Response(500, interface.text('Errors', 'Failed to parse Gemini API response: {}').format(str(e)))

        error_detail = ''
        try:
            error_data = resp.json()
            error_detail = error_data.get('error', {}).get('message', '')
        except ValueError:
            error_detail = ''

        if resp.status_code in (401, 403):
            return Response(resp.status_code, interface.text('Errors', 'Invalid API key.'))
        if resp.status_code == 400:
            if 'api key' in error_detail.lower():
                return Response(400, interface.text('Errors', 'Invalid API key.'))
            return Response(
                400,
                error_detail or interface.text('Errors', 'Translation failed with error code: {}').format(resp.status_code)
            )
        if resp.status_code == 429:
            return Response(429, interface.text('Errors', 'Your quota has exceeded!'))
        if resp.status_code in (500, 502, 503, 504):
            return Response(resp.status_code, interface.text('Errors', 'There was a temporary problem with the Gemini Service.'))

        return Response(
            resp.status_code,
            error_detail or interface.text('Errors', 'Translation failed with error code: {}').format(resp.status_code)
        )

    @staticmethod
    def __mymemory(text: str) -> Response:
        if len(text) > 500:
            return Response(404, interface.text('Errors', 'A maximum of 500 characters is allowed.'))

        src = languages.source
        dst = languages.destination

        if src and src.google and dst and dst.google:
            payload = {
                'langpair': '{}|{}'.format(src.google, dst.google),
                'q': text
            }

            url = 'https://api.mymemory.translated.net/get'
            ua = ('Mozilla/5.0 (Windows NT 10.0; Win64; x64) '
                  'AppleWebKit/537.36 (KHTML, like Gecko) '
                  'Chrome/122.0.0.0 Safari/537.36')

            try:
                req = requests.get(url, params=payload, headers={'User-Agent': ua}, timeout=10)
                if req.status_code == 200:
                    content = req.json()
                    return Response(200, content['responseData']['translatedText'])
                else:
                    return Response(req.status_code,
                                    interface.text('Errors', 'Translation failed with error code: {}').format(
                                        req.status_code))
            except Exception as e:
                return Response(500, str(e))

        return Response(404, interface.text('Errors', 'Language code not found!'))


translator = Translator()
