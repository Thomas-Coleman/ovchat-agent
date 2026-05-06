import argparse
import re
import sys
from pathlib import Path
from urllib.parse import quote

from agent.config import load_config
from agent.sessions import SessionManager


def _obsidian_link(display: str, vault_name: str, file: str) -> str:
    """Wrap display text with an OSC 8 terminal hyperlink opening file in Obsidian."""
    url = f"obsidian://open?vault={quote(vault_name)}&file={quote(file)}"
    return f"\033]8;;{url}\033\\{display}\033]8;;\033\\"


# Matches [[Wiki Link]] style references the LLM produces
_WIKI_LINK_RE = re.compile(r"\[\[([^\]\n]+)\]\]")

# Matches vault-relative paths ending in .md, e.g. "Folder/Note Name.md" or "Note.md"
_MD_PATH_RE = re.compile(r"(?<![`\w/])((?:[\w][^<>\n\"']*?/)*[\w][^<>\n\"']*?\.md)(?![\w/])")


def linkify(text: str, vault_name: str) -> str:
    """Replace [[wiki links]] and bare .md paths with clickable Obsidian URIs."""
    text = _WIKI_LINK_RE.sub(
        lambda m: _obsidian_link(f"[[{m.group(1)}]]", vault_name, m.group(1)), text
    )
    text = _MD_PATH_RE.sub(
        lambda m: _obsidian_link(m.group(1), vault_name, m.group(1)), text
    )
    return text


DEFAULT_CONFIG = "config.yaml"


def cmd_list(manager: SessionManager) -> None:
    sessions = manager.list_sessions()
    if not sessions:
        print("No sessions found.")
        return
    print(f"{'ID':<38}  {'Created':<19}  Preview")
    print("─" * 95)
    for s in sessions:
        created = s.created_at[:19].replace("T", " ")
        preview = (s.preview or "(no messages yet)")[:50]
        print(f"{s.id:<38}  {created:<19}  {preview}")


def cmd_chat(session_id: str, manager: SessionManager, graph, vault_name: str = "") -> None:
    thread_config = {"configurable": {"thread_id": session_id}}
    is_first_message = manager.get_session(session_id).preview is None

    print(f"Session: {session_id}")
    print("Type 'exit' or press Ctrl-C to quit.\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print()
            break

        if user_input.lower() in ("exit", "quit"):
            break
        if not user_input:
            continue

        if is_first_message:
            manager.set_preview(session_id, user_input)
            is_first_message = False

        response = graph.invoke(
            {"messages": [("user", user_input)]},
            config=thread_config,
        )
        messages = response.get("messages", [])
        last_ai = next(
            (m for m in reversed(messages) if m.type == "ai" and m.content),
            None,
        )
        if last_ai:
            content = linkify(last_ai.content, vault_name) if vault_name else last_ai.content
            print(f"Assistant: {content}\n")
        else:
            print("Assistant: (no response)\n")


def main():
    parser = argparse.ArgumentParser(description="Chat with your Obsidian vault")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="Path to config.yaml")
    parser.add_argument("--session", metavar="ID", help="Resume an existing session by ID")
    parser.add_argument("--list", action="store_true", help="List all sessions with previews")
    args = parser.parse_args()

    config = load_config(args.config)
    manager = SessionManager(config.sessions.db_path)
    vault_name = Path(config.vault.path).name

    if args.list:
        cmd_list(manager)
        return

    from agent.graph import build_graph
    print("Loading model and connecting to vault...")
    graph = build_graph(config)

    if args.session:
        if manager.get_session(args.session) is None:
            print(f"Session not found: {args.session}")
            sys.exit(1)
        session_id = args.session
    else:
        session = manager.create_session()
        session_id = session.id
        print(f"New session: {session_id}\n")

    cmd_chat(session_id, manager, graph, vault_name)


if __name__ == "__main__":
    main()
