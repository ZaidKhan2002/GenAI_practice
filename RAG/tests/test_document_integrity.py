from rag.explore_dataset import load_documents, verify_documents

docs = load_documents()
print("PASS: approved content loads")


def expect_rejection(name, action):
    try:
        action()
    except (ValueError, RuntimeError) as error:
        print(f"PASS: {name} -> {error}")
    else:
        print(f"FAIL: {name} was accepted")


changed_text = [dict(docs[0], text=docs[0]["text"] + " x")] + docs[1:]
wrong_id = [dict(docs[0], document_id="other_doc")] + docs[1:]

expect_rejection("unapproved request", lambda: load_documents("other_doc"))
expect_rejection("empty pages", lambda: verify_documents([]))
expect_rejection("changed text", lambda: verify_documents(changed_text))
expect_rejection("missing page", lambda: verify_documents(docs[1:]))
expect_rejection("wrong document ID", lambda: verify_documents(wrong_id))