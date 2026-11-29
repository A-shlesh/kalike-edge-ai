
**Built with Llama.** Kalike's fallback model is Llama 3.2 1B Instruct (SpinQuant), licensed under the **Llama 3.2 Community License Agreement**, Copyright © Meta Platforms, Inc. All Rights Reserved. The full agreement is in `licenses/LLAMA_3.2_COMMUNITY_LICENSE.md` in the Pi bundle, and at https://www.llama.com/llama3_2/license/. Use is also subject to Meta's Acceptable Use Policy: https://www.llama.com/llama3_2/use-policy/.

| Component | Licence | Where |
|---|---|---|
| Qwen3-1.7B (lead model, exported here to `.pte`) | Apache License 2.0 | https://huggingface.co/Qwen/Qwen3-1.7B |
| Llama 3.2 1B Instruct SpinQuant `.pte` (pre-exported by the ExecuTorch community) | Llama 3.2 Community License | https://huggingface.co/executorch-community/Llama-3.2-1B-Instruct-SpinQuant_INT4_EO8-ET |
| ExecuTorch v1.6.0 (`llama_main`, `libllama_runner.so`) | BSD 3-Clause | https://github.com/pytorch/executorch |
| XNNPACK, KleidiAI (compiled into the runner) | BSD 3-Clause / Apache 2.0 | https://github.com/google/XNNPACK, https://gitlab.arm.com/kleidi/kleidiai |
| libatomic.so.1 (from Debian 12 GCC 12) | GPLv3 with the GCC Runtime Library Exception | https://gcc.gnu.org/onlinedocs/libstdc++/manual/license.html |
| CMU Pronouncing Dictionary (`vendor/nltk_data`) | BSD-style; notice kept in its README | http://www.speech.cs.cmu.edu/cgi-bin/cmudict |
| Python packages (numpy, rapidfuzz, textstat, nltk, PyYAML, psutil, rich, …) | their own licences (BSD / MIT / Apache 2.0) | see each package |

Test passages in `data/passages/` and `tests/torture/` were written for this project.
