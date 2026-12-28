(() => {
  "use strict";

  const CHAT_ENDPOINT = "/api/chat/message";
  const MAX_MESSAGE_LENGTH = 4000;

  const reducedMotionQuery = window.matchMedia(
    "(prefers-reduced-motion: reduce)",
  );

  class ChatRequestError extends Error {}

  function setupNavigation() {
    const header = document.querySelector(".site-header");
    const toggle = document.getElementById("nav-toggle");
    const navigation = document.getElementById("primary-navigation");

    if (!header || !toggle || !navigation) {
      return;
    }

    const setOpen = (open) => {
      header.classList.toggle("nav-open", open);
      document.body.classList.toggle("nav-open", open);
      toggle.setAttribute("aria-expanded", String(open));
      toggle.setAttribute(
        "aria-label",
        open ? "Close navigation menu" : "Open navigation menu",
      );
    };

    toggle.addEventListener("click", () => {
      setOpen(!header.classList.contains("nav-open"));
    });

    navigation.querySelectorAll("a").forEach((link) => {
      link.addEventListener("click", () => setOpen(false));
    });

    document.addEventListener("keydown", (event) => {
      if (event.key === "Escape" && header.classList.contains("nav-open")) {
        setOpen(false);
        toggle.focus();
      }
    });

    window.addEventListener("resize", () => {
      if (window.innerWidth > 860) {
        setOpen(false);
      }
    });

    const updateScrollBorder = () => {
      header.classList.toggle("is-scrolled", window.scrollY > 8);
    };

    updateScrollBorder();
    window.addEventListener("scroll", updateScrollBorder, { passive: true });
  }

  function setupRevealAnimations() {
    const items = document.querySelectorAll(".reveal");
    if (!items.length) {
      return;
    }

    if (
      reducedMotionQuery.matches ||
      !("IntersectionObserver" in window)
    ) {
      items.forEach((item) => item.classList.add("is-visible"));
      return;
    }

    const observer = new IntersectionObserver(
      (entries, currentObserver) => {
        entries.forEach((entry) => {
          if (!entry.isIntersecting) {
            return;
          }
          entry.target.classList.add("is-visible");
          currentObserver.unobserve(entry.target);
        });
      },
      {
        rootMargin: "0px 0px -8% 0px",
        threshold: 0.12,
      },
    );

    items.forEach((item) => observer.observe(item));
  }

  function setupCopyrightYear() {
    const year = document.getElementById("copyright-year");
    if (year) {
      year.textContent = String(new Date().getFullYear());
    }
  }

  function setupChat() {
    const shell = document.getElementById("chat-shell");
    const messages = document.getElementById("chat-messages");
    const form = document.getElementById("chat-form");
    const input = document.getElementById("chat-input");
    const sendButton = document.getElementById("send-button");
    const statusText = document.getElementById("chat-status-text");
    const charCount = document.getElementById("char-count");
    const starters = document.getElementById("chat-starters");

    if (
      !shell ||
      !messages ||
      !form ||
      !input ||
      !sendButton ||
      !statusText ||
      !charCount ||
      !starters
    ) {
      return;
    }

    let isSubmitting = false;
    let pendingMessage = null;
    let typingIndicator = null;
    let errorNotice = null;

    const scrollToLatest = () => {
      window.requestAnimationFrame(() => {
        if (reducedMotionQuery.matches) {
          messages.scrollTop = messages.scrollHeight;
          return;
        }
        messages.scrollTo({
          top: messages.scrollHeight,
          behavior: "smooth",
        });
      });
    };

    const resizeInput = () => {
      input.style.height = "auto";
      input.style.height = `${Math.min(input.scrollHeight, 140)}px`;
    };

    const updateComposer = () => {
      const value = input.value;
      const length = value.length;
      const isValid =
        value.trim().length > 0 &&
        length <= MAX_MESSAGE_LENGTH &&
        !isSubmitting;

      charCount.textContent = `${length.toLocaleString("en-US")} / ${MAX_MESSAGE_LENGTH.toLocaleString("en-US")}`;
      charCount.classList.toggle("is-over-limit", length > MAX_MESSAGE_LENGTH);
      input.setAttribute(
        "aria-invalid",
        length > MAX_MESSAGE_LENGTH ? "true" : "false",
      );
      sendButton.disabled = !isValid;
      resizeInput();
    };

    const setLoading = (loading) => {
      isSubmitting = loading;
      shell.classList.toggle("is-loading", loading);
      statusText.textContent = loading ? "Thinking..." : "Ready to help";
      starters
        .querySelectorAll("button")
        .forEach((button) => {
          button.disabled = loading;
        });
      updateComposer();
    };

    const createMessage = (role, text) => {
      const article = document.createElement("article");
      article.className = `message message--${role} message-enter`;

      if (role === "assistant") {
        const avatar = document.createElement("span");
        avatar.className = "message-avatar";
        avatar.setAttribute("aria-hidden", "true");

        const image = document.createElement("img");
        image.src = "/static/assets/homely-mark.svg";
        image.width = 18;
        image.height = 18;
        image.alt = "";
        avatar.appendChild(image);
        article.appendChild(avatar);
      }

      const body = document.createElement("div");
      body.className = "message-body";

      const author = document.createElement("span");
      author.className = "message-author";
      author.textContent = role === "assistant" ? "Homely AI" : "You";

      const bubble = document.createElement("div");
      bubble.className = "message-bubble";

      const paragraph = document.createElement("p");
      paragraph.textContent = text;

      bubble.appendChild(paragraph);
      body.append(author, bubble);
      article.appendChild(body);
      return article;
    };

    const appendMessage = (role, text) => {
      messages.appendChild(createMessage(role, text));
      scrollToLatest();
    };

    const showTyping = (visible) => {
      if (visible && !typingIndicator) {
        const article = document.createElement("article");
        article.className = "message message--assistant message-enter";
        article.setAttribute("aria-label", "Homely AI is thinking");

        const avatar = document.createElement("span");
        avatar.className = "message-avatar";
        avatar.setAttribute("aria-hidden", "true");

        const image = document.createElement("img");
        image.src = "/static/assets/homely-mark.svg";
        image.width = 18;
        image.height = 18;
        image.alt = "";
        avatar.appendChild(image);

        const body = document.createElement("div");
        body.className = "message-body";

        const author = document.createElement("span");
        author.className = "message-author";
        author.textContent = "Homely AI";

        const bubble = document.createElement("div");
        bubble.className = "message-bubble typing-bubble";

        for (let index = 0; index < 3; index += 1) {
          const dot = document.createElement("span");
          dot.className = "typing-dot";
          dot.setAttribute("aria-hidden", "true");
          bubble.appendChild(dot);
        }

        const label = document.createElement("span");
        label.className = "sr-only";
        label.textContent = "Homely AI is thinking";

        body.append(author, bubble, label);
        article.append(avatar, body);
        messages.appendChild(article);
        typingIndicator = article;
        scrollToLatest();
      } else if (!visible && typingIndicator) {
        typingIndicator.remove();
        typingIndicator = null;
      }
    };

    const clearError = () => {
      if (errorNotice) {
        errorNotice.remove();
        errorNotice = null;
      }
    };

    const showError = (message) => {
      clearError();

      const notice = document.createElement("div");
      notice.className = "chat-error";
      notice.setAttribute("role", "alert");

      const text = document.createElement("p");
      text.textContent = message;

      const retryButton = document.createElement("button");
      retryButton.className = "chat-retry-button";
      retryButton.type = "button";
      retryButton.textContent = "Try again";
      retryButton.addEventListener("click", () => {
        if (!isSubmitting && pendingMessage) {
          clearError();
          requestReply(pendingMessage);
        }
      });

      notice.append(text, retryButton);
      messages.appendChild(notice);
      errorNotice = notice;
      scrollToLatest();
    };

    const safeErrorMessage = (response, payload) => {
      if (response.status === 422) {
        return "Please check your message and try again.";
      }
      if (
        payload &&
        typeof payload.detail === "string" &&
        payload.detail.length <= 180
      ) {
        return payload.detail;
      }
      if (response.status === 429) {
        return "Too many messages right now. Please try again shortly.";
      }
      return "Homely AI is temporarily unavailable. Please try again.";
    };

    const requestReply = async (message) => {
      setLoading(true);
      showTyping(true);

      try {
        const response = await fetch(CHAT_ENDPOINT, {
          method: "POST",
          headers: {
            Accept: "application/json",
            "Content-Type": "application/json",
          },
          credentials: "same-origin",
          body: JSON.stringify({ message }),
        });

        let payload = null;
        try {
          payload = await response.json();
        } catch (_error) {
          payload = null;
        }

        if (!response.ok) {
          throw new ChatRequestError(safeErrorMessage(response, payload));
        }
        if (
          !payload ||
          typeof payload.conversation_id !== "string" ||
          typeof payload.reply !== "string" ||
          typeof payload.outcome !== "string"
        ) {
          throw new ChatRequestError(
            "The assistant returned an unexpected response. Please try again.",
          );
        }

        showTyping(false);
        appendMessage("assistant", payload.reply);
        pendingMessage = null;
      } catch (error) {
        showTyping(false);
        if (error instanceof ChatRequestError) {
          showError(error.message);
        } else {
          showError(
            "We couldn't reach Homely AI. Check your connection and try again.",
          );
        }
      } finally {
        setLoading(false);
      }
    };

    const sendMessage = (rawMessage) => {
      if (isSubmitting) {
        return;
      }

      const message = rawMessage.trim();
      if (!message) {
        input.focus();
        return;
      }
      if (message.length > MAX_MESSAGE_LENGTH) {
        showError(
          `Messages can be up to ${MAX_MESSAGE_LENGTH.toLocaleString("en-US")} characters.`,
        );
        return;
      }

      clearError();
      starters.hidden = true;
      pendingMessage = message;
      appendMessage("user", message);
      input.value = "";
      updateComposer();
      requestReply(message);
    };

    form.addEventListener("submit", (event) => {
      event.preventDefault();
      sendMessage(input.value);
    });

    input.addEventListener("input", updateComposer);
    input.addEventListener("keydown", (event) => {
      if (
        event.key === "Enter" &&
        !event.shiftKey &&
        !event.isComposing &&
        event.keyCode !== 229
      ) {
        event.preventDefault();
        if (!sendButton.disabled) {
          form.requestSubmit();
        }
      }
    });

    starters.querySelectorAll(".starter-prompt").forEach((button) => {
      button.addEventListener("click", () => {
        if (!isSubmitting) {
          sendMessage(button.dataset.prompt || button.textContent || "");
        }
      });
    });

    updateComposer();
  }

  setupNavigation();
  setupRevealAnimations();
  setupCopyrightYear();
  setupChat();
})();
