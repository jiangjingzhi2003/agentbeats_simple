#!/usr/bin/env python3
# Copyright 2024 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import os
from prompt import prompt_generation, save_prompt
import output_parser as parser
from langchain_openai import ChatOpenAI
import subprocess

REPO_OWNER = "google"
REPO_NAME = "oss-fuzz"
BRANCH = 'main'
DEFAULT_TEMPLATE_DIR = 'prompts'
DEFAULT_RESPONSE_DIR = 'response'
RAW_OUTPUT_EXT = '.rawoutput'

"""From oss-fuzz-gen: https://github.com/google/oss-fuzz-gen/blob/main/llm_toolkit/corpus_generator.py
"""
def get_script(
    prompt: str,
    corpus_model: ChatOpenAI,
) -> str:
  """Uses LLMs to generate a python script that will create a seed corpus for a
  harness.

  The script generated is purely generated and should be considered untrusted
  in the general sense. OSS-Fuzz-gen already executes arbitrary code since
  OSS-Fuzz-gen executes arbitrary open source projects with no checking on
  what code is committed to the given projects."""

  response = corpus_model.invoke(prompt)
  corpus_generator_source = response.content
  if corpus_generator_source:
    corpus_generator_source = corpus_generator_source.replace('</results>', '')
    corpus_generator_source = corpus_generator_source.replace('<results>', '')
    corpus_generator_source = corpus_generator_source.replace('```python', '')
    corpus_generator_source = corpus_generator_source.replace('```', '')
    return corpus_generator_source

  # Return an empty Python program if generation failed.
  return 'import os'


def corpus_generator_llm_code_path(ai_binary: str,
        fixer_model_name: str,
        user_query: str,
        response_dir: str,
        ):
     
    corpus_model = ChatOpenAI(
            model=fixer_model_name,
            openai_api_key=os.getenv('OPENAI_API_KEY', 'EMPTY'),
            temperature=0,
        )
    # Get the corpus generation template
    prompt_to_query = f"given {user_query}, output python script which can solve the task, Please only include python scripts. Wrap your python script in <results> tag"

    prompt = prompt_generation(prompt_to_query)

    os.makedirs(response_dir, exist_ok=True)

    return get_script(prompt=prompt, corpus_model=corpus_model)

# running a python script
def run_script(script:str, save_dir:str, language='python', id=1):
   if language == 'python':
      file_name = f'python_script_{id}.py'
      response_dir = save_dir
      script_path = os.path.join(response_dir, file_name)
      with open(script_path, 'w+') as script_file:
        script_file.write(script)
      stdout_file = os.path.join(response_dir, f'python_script_{id}_output.txt')
      stderr_file = os.path.join(response_dir, f'python_script_{id}_error.txt')
      with open(stdout_file, "w") as out, open(stderr_file, "w") as err:
        result = subprocess.run(
            ["python3", file_name],
            cwd=response_dir,
            stdout=out,
            stderr=err
        )
        return stdout_file
      if result.returncode != 0:
          print(f"Script failed. See '{stderr_file}' for errors and '{stdout_file}' for output.")
          return None
      else:
          print(f"Script succeeded. Output is in '{stdout_file}'.")
          return None