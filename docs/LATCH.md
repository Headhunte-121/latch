# Latch

**An AI helper that runs on your own computer.** It codes with you, builds small projects with a whole team of AI roles, hunts for bugs in code, and tests websites like a real tester, up to a finished bug report with a film from a real iPad.

You open it in the browser, choose a folder or a website, and say what you want. It started on 28 November 2026 as a hobby project.

## Contents

1. [What it can do](#1-what-it-can-do)
2. [Chat: the coding assistant](#2-chat-the-coding-assistant)
3. [Autopilot: a small AI company](#3-autopilot-a-small-ai-company)
4. [Find bugs and Fix bugs](#4-find-bugs-and-fix-bugs)
5. [Script tester: testing websites](#5-script-tester-testing-websites)
6. [Old tester](#6-old-tester)
7. [Models](#7-models)
8. [Safety](#8-safety)
9. [Results so far](#9-results-so-far)
10. [What it cannot do yet](#10-what-it-cannot-do-yet)
11. [What you need](#11-what-you-need)

---

## 1. What it can do

| Mode | You give it | You get | How far it is |
|---|---|---|---|
| Chat, ask before changes | A question or a small job | Changes to your code, each one after your OK | Works |
| Chat, apply automatically | The same | Changes at once, each with Undo | Works |
| Chat, plan first | A bigger job | A plan. Nothing changes until you start it | Works |
| Autopilot | A few words, such as "build me a calculator" | A planned, built and tested project | Experimental |
| Find bugs | A code folder | A list of proven bugs. Nothing is changed | Experimental |
| Fix bugs | A code folder | Repaired bugs | Experimental |
| Script tester | A test brief for a website | Finished bug reports with film and picture | The strongest part |
| Old tester | A test brief | A bug report, also old website against new | Works, being replaced |

---

## 2. Chat: the coding assistant

You choose one project folder and talk to the model. It reads, searches, changes files, runs commands and tests, and shows you every step as it happens.

**Working with code**
- Reads and searches the project, and knows its files, functions and classes
- Changes only the pieces of a file that need it, and shows each change as a before-and-after view
- Creates, renames and deletes files
- Checks its own changes: one that would break the file goes back to the model
- Runs commands and tests, and shows their output live

**Working with you**
- Three ways: ask before changes, apply automatically, or plan first
- **Undo** for every change, deletion and renaming
- Say no with a reason, and it tries it your way
- Write to it while it works; it reads your message before the next step
- **Stop** at any time
- A short to-do list for longer jobs
- Remembers the conversation
- Attach files with `@`, and paste or drop screenshots
- Notes about your project in a file, which it reads each time

**Helpers behind the scenes**
- A second model can review a change before you accept it
- A cheaper model can do the reading and summarising
- When the main model is not available, a fallback takes over
- Reads web pages and searches the web, after asking you
- More tools can be connected through MCP, an open standard for AI tools

---

## 3. Autopilot: a small AI company

You type a few words. Latch then works like a small software company:

1. **Questions**, each with a suggested answer
2. **Research** on the web, where it helps
3. **Planning meeting:** product manager, designer, architects and others write their part, overseers criticise it, and everyone revises
4. **Building:** up to 6 tasks at the same time. For each one the tests are written first, then the code by one of 43 specialists, then a reviewer checks it. When it fails, a fixer and a senior developer step in
5. **Testing:** all tests together. A web page is opened and its buttons are pressed
6. **Your files are changed only now**, with a backup
7. **Quality department:** inspectors look for bugs and gaps. What they find goes into another round

| Setting | For |
|---|---|
| Auto | It chooses one itself |
| Quick | A small change, no questions and no meeting |
| Standard | Normal jobs, up to 2 rounds of checking |
| Deep | Every role there is, up to 4 rounds. Large and slow |

**The office screen** shows all this as people at desks: who is working on what, for how long, and what they wrote. There is a whiteboard, a news feed and a full log.

---

## 4. Find bugs and Fix bugs

**Find bugs** sends a group of "hunters" through your code, up to 18 kinds, such as logic, security, speed and accessibility. Each suspicion has to be proven by a failing test or survive a second reader. Nothing is changed.

**Fix bugs** does the same, then plans and builds the repairs, and hunts again, up to 3 times. If the repairs do not work together, those that break nothing are kept.

Well-known checking programs that need no AI run along with it.

---

## 5. Script tester: testing websites

You paste a test brief: what to test, what to leave alone, and which kinds of bugs count. Latch does the rest, and you follow it live.

### How a bug becomes a report

1. **Looks around.** Up to 16 hidden browsers map the site, also the links in closed menus
2. **Hunts.** It does the same steps side by side with one thing changed, such as another quantity, sorting or a wrong entry, and compares what happens. Sums, quantities, sorting and filters come first
3. **Proves it.** The bug has to show again for a brand-new visitor
4. **Repeats it on a real iPad**, with real touches, and films it
5. **Writes the report:** title, steps, expected and actual result, type, severity, film and picture
6. **Checks its own steps.** When the report is shorter than the proof, its steps are done once more to see that they show the bug by themselves

Every bug goes this way on its own. The first report is ready while the hunt is still going on.

### Features

**Finding**
- Reads the website's own code for ideas, with several large models at once
- Finds wrong sums, controls without effect, lost entries, wrong sorting, filters that let the wrong things through, dead links and messages that vanish after seconds
- Reads pages for wrong words, and measures on the iPad whether texts are cut off or overlap
- Remembers a site, so the next test starts faster

**Sorting**
- Puts repeats together, and keeps different bugs apart
- Compares each find with the list of known bugs
- Gives type and severity by fixed rules, and names the rule
- Spends no time on kinds of bugs the test does not pay for
- Marks a real bug that may be out of scope, and leaves the decision to you
- Keeps everything it sorted out, with the reason, so a real bug can be taken back

**On the page**
- What is being tested, judged, waiting, proved, unclear and wrong, with totals and a progress bar
- Each bug with its category, film, picture and finished report, ready to copy
- Stop at any time; what was found is kept

**When something goes wrong**
- The website is down: it waits and goes on by itself
- The iPad is locked or offline: the laptop beeps, and the bug is done again afterwards
- A step does not work: the model looks at the screen and finds a way on
- The online model stalls: the question is asked again

---

## 6. Old tester

The first version of the website tester. It is slower and is being replaced, but it can do one thing the new one cannot yet: compare the old version of a website with the new one, page by page.

---

## 7. Models

- **On your own computer** through Ollama. Then your code stays on it
- **Online:** Google, OpenAI, Anthropic, NVIDIA, OpenRouter, Groq, Mistral, DeepSeek, or a server of your own
- **A different model for each job:** main, fallback, reviewer, helper and worker

Small local models are fine for simple jobs. Autopilot and the script tester need a large one; they were built with NVIDIA's Nemotron 3.5 Super, which was free to use.

---

## 8. Safety

**With your files**
- It works only in the folder you choose
- It asks before changes, commands and web pages, unless you allow them
- Password and key files are not shown to the model
- After reading from the web it asks again, whatever you had allowed, because a web page could try to trick the model

**On websites**
- It never places an order, whatever the model wants
- On public sites it creates no accounts and sends no messages
- It stays on the website under test, and slows down when the site complains
- On a live site that did not ask for a test, it stays out of everything the site closes to automated visitors
- On the iPad it uses its own tab and never touches yours

Automated testing should only be used where it is allowed.

---

## 9. Results so far

Measured on 23 and 24 December 2026.

| Test | Result |
|---|---|
| Time to the first finished report, on a shop it had to learn from scratch | **13 minutes**. The old way took 53 to 62 |
| Finished reports in the first 26 minutes of that test | **10**, before a person had checked them |
| Practice shop with bugs put in on purpose | **15 real bugs** in one test, 6 wrong ones on top |
| Own test shop with 30 hidden bugs | **23 found** |
| A live, well-kept clothing shop, earlier version | 6 real, 10 wrong or repeated, 1 open |
| Cost of the online model for one test | Free here. About $1.35 at a paid provider, estimated |
| Autopilot with a real model | One calculator built, in about 45 minutes |
| Fix bugs with a real model | One try, which failed |

**Some bugs it found in the practice shop**
- Goods worth $37.77 cost $37.76
- Sorting from A to Z lists the products from Z to A
- A minimum price of $12 still shows products for $9.17
- The line total always says $00.00
- "Home" opens the contact page

**How to read these numbers:** they come from one or two tests each. The practice shop was also used to improve the tester, so on new sites it may find less. The results were checked by the AI that helped to build it, not by an outside person.

---

## 10. What it cannot do yet

- **Script tester:** part of what it reports is wrong, so a person checks every report. It has not been used in a paid test yet. It cannot turn the iPad, or test areas behind a login on live sites
- **Autopilot, Find bugs and Fix bugs:** hardly tried with a real model. Do not trust them with important work
- **Chat with a small local model:** it makes mistakes, so read each change
- **Commands** run with your own rights and are not locked in. Read them before you allow them
- It is made for one person on one Windows laptop, not for a team

---

## 11. What you need

| For | Needed |
|---|---|
| Everything | Windows 11, Python 3.12 or newer, a browser |
| Chat with a local model | Ollama and a small model such as `qwen3.5:4b` |
| Autopilot and script tester | A key for a large online model |
| iPad part | An iPad with Developer Mode, a cable, and some setup |

Latch is started with one command and opens in the browser. The chat runs after a few minutes of setup; the iPad part takes longer.
