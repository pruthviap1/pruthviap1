# Applied AI · Python

I’m interested in what happens when an AI system is uncertain. Can it show its evidence, ask for help or stop before taking an action?

I’m looking for entry-level roles in **AI engineering, applied machine learning and agent development**.

## Featured project · [Dispatch Lab](https://github.com/pruthviap1/dispatch-lab)

A field service agent proposes a repair schedule and waits for approval. If a technician becomes unavailable, it discards the old approval, checks backup routes and asks again.

**LangGraph · MCP · FastAPI · SQLite** &nbsp; [See the console](https://github.com/pruthviap1/dispatch-lab/blob/main/docs/console.png) · [Explore the benchmark](https://github.com/pruthviap1/dispatch-lab#what-the-benchmark-measures)

Across 120 synthetic shifts, the impact-first planner covered 400 visits. Assigning the nearest eligible technician in ticket order covered 353. The repository includes an offline demo and tests for stale decisions, retries and restarts.

## Research and document assistants

| Project | What to try | Tools |
| --- | --- | --- |
| **[Agentic AI Research Assistant](https://github.com/pruthviap1/agentic-ai-research-assistant)** | Ask how retrieval helps question answering. Follow the tool calls and check the quotes against the sources. | LangChain, RAG, Ollama, arXiv |
| **[Enterprise Document AI Assistant](https://github.com/pruthviap1/enterprise-document-ai-assistant)** | Ask when to submit travel receipts. Switch departments and see which sources the assistant can find. | LangChain, ChromaDB, PDF processing |
| **[AI Research Paper Summarizer](https://github.com/pruthviap1/ai-research-paper-summarizer)** | Check whether the summary keeps the paper’s main limitation and points to the right page. | pypdf, TF-IDF, local LLM |

## Computer vision and machine learning

| Project | What to try | Tools |
| --- | --- | --- |
| **[Smart Traffic Analytics](https://github.com/pruthviap1/smart-traffic-analytics)** | Replay three simulated vehicle tracks. Only two cross the line. | YOLOv8, ByteTrack, OpenCV |
| **[Network Anomaly Detection](https://github.com/pruthviap1/network-anomaly-detection)** | Change the alert threshold and count how many extra outliers and false alarms appear. | scikit-learn, Isolation Forest |
| **[Lung Disease Detection](https://github.com/pruthviap1/lung-disease-detection)** | Inspect an educational X-ray training pipeline. The demo uses synthetic shapes and has no clinical validation. | PyTorch, multi-label CNN |
| **[Cyberbullying Detection](https://github.com/pruthviap1/cyberbullying-detection)** | Compare two classifiers and inspect examples where the selected model misread feedback or praise. | TF-IDF, logistic regression, linear SVM |

Run `python app.py --demo` after following the setup in any of these seven repositories. The examples use sample data and run without an API key. The three language projects also support optional local language models.

## Interactive experiments

These four projects include offline browser demos.

| Project | What to try | Main techniques |
| --- | --- | --- |
| **[Trace Desk](https://github.com/pruthviap1/trace-desk)** | Give the incident agent a smaller budget and see whether it still recommends a rollback. | Bayesian planning, tool selection, SQLite, human approval |
| **[Parcel Lens](https://github.com/pruthviap1/parcel-lens)** | Ask about a broken delivery, then ask a question outside the handbook. | BM25, character trigrams, local RAG, citation checks |
| **[Routeformer](https://github.com/pruthviap1/routeformer)** | Generate a journey with and without grammar rules. | NumPy, causal attention, backpropagation, sampling |
| **[Inkshift](https://github.com/pruthviap1/inkshift)** | Move a digit one pixel and compare two trained classifiers. | scikit-learn, computer vision, conformal prediction |

**What changed in Inkshift?** A one-pixel shift reduced the original digit classifier’s accuracy from **95.6% to 44.9%**. Adding translated training examples brought shifted accuracy up to **88.7%**, with a cost on clean and noisy images.
