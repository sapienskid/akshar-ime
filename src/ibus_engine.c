// src/ibus_engine.c — IBus front end for the Akshar engine (Rust, via c_api.rs).
//
// Two invariants hold for every key:
//   * nothing typed is ever lost — Escape and Shift+Enter commit raw Latin;
//   * text is committed in the order it was typed — a symbol never reaches
//     the application while a word is still pending in the preedit.
//
// Key features:
//   * Shift+Space or F9 toggles Nepali <-> English pass-through mode (with panel badge).
//   * Shift+Return commits raw Latin; Escape commits raw Latin (never drops input).
//   * Buffers URLs, emails, @handles, #hashtags, time/unit tokens (10am, 10:30pm, 10kg),
//     decimals, and dotted abbreviations before committing.
//   * Mid-word preedit editing with Left/Right/Home/End/BackSpace/Delete.
//   * BackSpace immediately after Space-commit reverts the committed word back to preedit
//     when the application supports surrounding text.
//   * Per-instance prev_word context (never leaks across apps/windows).

#include <ibus.h>
#include <jansson.h>
#include <string.h>

// --- Rust FFI (src/c_api.rs) ---
void akshar_ime_engine_init(void);
void akshar_ime_engine_destroy(void);
char *akshar_ime_get_suggestions(const char *prefix);
void akshar_ime_confirm_word(const char *roman, const char *devanagari);
void akshar_ime_set_context_word(const char *devanagari);
void akshar_ime_flush_dictionary(void);
void akshar_ime_free_string(char *s);

#define ENGINE_BASE_NAME "devanagari-smart"
#define LOOKUP_PAGE_SIZE 8

typedef struct _IBusDevanagariEngine IBusDevanagariEngine;
typedef struct _IBusDevanagariEngineClass IBusDevanagariEngineClass;
struct _IBusDevanagariEngine
{
    IBusEngine parent;
    IBusLookupTable *table;
    IBusPropList *props;
    IBusProperty *mode_prop;
    GString *preedit;
    guint cursor_pos; // byte offset in ASCII preedit (0..=preedit->len)
    gboolean english_mode;
    GString *prev_word;
    // One-word undo buffer for BackSpace immediately after Space-commit.
    gboolean can_undo_commit;
    GString *last_roman;
    GString *last_committed;
};
struct _IBusDevanagariEngineClass
{
    IBusEngineClass parent;
};

G_DEFINE_TYPE(IBusDevanagariEngine, ibus_devanagari_engine, IBUS_TYPE_ENGINE)
#define IBUS_TYPE_DEVANAGARI_ENGINE (ibus_devanagari_engine_get_type())

static guint g_instances = 0;

// --- Helpers ---

static gboolean is_ascii_letter(guint keyval)
{
    return keyval < 0x80 && g_ascii_isalpha((gchar)keyval);
}

static gboolean is_ascii_digit(guint keyval)
{
    return keyval >= '0' && keyval <= '9';
}

static gboolean is_token_buffer_char(const IBusDevanagariEngine *self, guint keyval)
{
    if (keyval >= 0x80)
        return FALSE;
    gchar c = (gchar)keyval;
    if (is_ascii_letter(keyval))
        return TRUE;

    const gchar *s = self->preedit->str;
    gsize len = self->preedit->len;
    if (len == 0)
    {
        return c == '@' || c == '#' || is_ascii_digit(keyval);
    }
    // Keep URLs, emails, handles, hashtags, code identifiers, times, and units together.
    gboolean is_special = (s[0] == '@' || s[0] == '#' || g_str_has_prefix(s, "http:") ||
                           g_str_has_prefix(s, "https:") || g_str_has_prefix(s, "www.") ||
                           strchr(s, '@') != NULL || strstr(s, "://") != NULL ||
                           strchr(s, '_') != NULL || strchr(s, ':') != NULL);
    if (is_special)
    {
        return g_ascii_isalnum(c) ||
               strchr("._:@#/-+?=&%~", c) != NULL;
    }
    if (c == '_' || c == '@' || c == ':')
        return TRUE;
    // Allow "." inside abbreviations/domains/decimals (e.g. "a.m.", "1.5", "example.com").
    if (c == '.')
    {
        gchar prev = s[len - 1];
        if (g_ascii_isdigit(prev))
            return TRUE;
        if (g_str_has_prefix(s, "www") || strchr(s, '.') != NULL)
            return TRUE;
        if (len == 1 && (prev == 'a' || prev == 'A' || prev == 'p' || prev == 'P' ||
                         prev == 'e' || prev == 'E' || prev == 'i' || prev == 'I'))
            return TRUE;
    }
    // Keep digits attached to letters/digits (10am, 10kg, 2026).
    if (is_ascii_digit(keyval) && g_ascii_isdigit(s[len - 1]))
        return TRUE;
    return FALSE;
}

static json_t *suggestions(const char *input)
{
    char *json = akshar_ime_get_suggestions(input);
    if (!json)
        return NULL;
    json_t *root = json_loads(json, 0, NULL);
    akshar_ime_free_string(json);
    if (root && !json_is_array(root))
    {
        json_decref(root);
        return NULL;
    }
    return root;
}

static gchar *top_suggestion(const char *input)
{
    json_t *root = suggestions(input);
    gchar *out = NULL;
    if (root && json_array_size(root) > 0 && json_is_string(json_array_get(root, 0)))
        out = g_strdup(json_string_value(json_array_get(root, 0)));
    if (root)
        json_decref(root);
    return out;
}

static void commit_string(IBusEngine *engine, const gchar *s)
{
    ibus_engine_commit_text(engine, ibus_text_new_from_string(s));
}

static void update_mode_property(IBusDevanagariEngine *self)
{
    if (!self->mode_prop)
        return;
    const gchar *label = self->english_mode ? "EN" : "ने";
    const gchar *tip = self->english_mode
                           ? "Akshar: English mode (Shift+Space or F9 for Nepali)"
                           : "Akshar: Nepali mode (Shift+Space or F9 for English)";
    ibus_property_set_label(self->mode_prop, ibus_text_new_from_string(label));
    ibus_property_set_tooltip(self->mode_prop, ibus_text_new_from_string(tip));
    ibus_engine_update_property((IBusEngine *)self, self->mode_prop);
}

static void reset_undo(IBusDevanagariEngine *self)
{
    self->can_undo_commit = FALSE;
    g_string_truncate(self->last_roman, 0);
    g_string_truncate(self->last_committed, 0);
}

static void clear_preedit(IBusDevanagariEngine *self)
{
    g_string_truncate(self->preedit, 0);
    self->cursor_pos = 0;
    ibus_lookup_table_clear(self->table);
    ibus_engine_hide_preedit_text((IBusEngine *)self);
    ibus_engine_hide_lookup_table((IBusEngine *)self);
}

static void update_preedit_and_lookup(IBusDevanagariEngine *self)
{
    IBusEngine *engine = (IBusEngine *)self;
    if (self->preedit->len == 0)
    {
        clear_preedit(self);
        return;
    }
    const gchar *roman = self->preedit->str;
    IBusText *pre_text = ibus_text_new_from_string(roman);
    ibus_text_append_attribute(pre_text, IBUS_ATTR_TYPE_UNDERLINE, IBUS_ATTR_UNDERLINE_SINGLE, 0,
                               g_utf8_strlen(roman, -1));
    ibus_engine_update_preedit_text_with_mode(engine, pre_text, self->cursor_pos, TRUE,
                                              IBUS_ENGINE_PREEDIT_COMMIT);

    ibus_lookup_table_clear(self->table);
    json_t *root = suggestions(roman);
    if (root)
    {
        size_t i;
        json_t *value;
        json_array_foreach(root, i, value)
        {
            if (json_is_string(value))
                ibus_lookup_table_append_candidate(
                    self->table, ibus_text_new_from_string(json_string_value(value)));
        }
        json_decref(root);
    }
    if (ibus_lookup_table_get_number_of_candidates(self->table) > 0)
        ibus_engine_update_lookup_table(engine, self->table, TRUE);
    else
        ibus_engine_hide_lookup_table(engine);
}

static void set_prev_word(IBusDevanagariEngine *self, const gchar *word)
{
    if (!word || !word[0])
        g_string_truncate(self->prev_word, 0);
    else
        g_string_assign(self->prev_word, word);
    akshar_ime_set_context_word(self->prev_word->str);
}

static void commit_raw_preedit(IBusDevanagariEngine *self)
{
    if (self->preedit->len == 0)
        return;
    gchar *roman = g_strdup(self->preedit->str);
    commit_string((IBusEngine *)self, roman);
    set_prev_word(self, "");
    reset_undo(self);
    g_free(roman);
    clear_preedit(self);
}

static void commit_preedit(IBusDevanagariEngine *self, gboolean learn, const gchar *trailing)
{
    if (self->preedit->len == 0)
        return;
    gchar *roman = g_strdup(self->preedit->str);
    gchar *word = NULL;

    guint n = ibus_lookup_table_get_number_of_candidates(self->table);
    guint cursor = ibus_lookup_table_get_cursor_pos(self->table);
    if (cursor < n)
    {
        IBusText *cand = ibus_lookup_table_get_candidate(self->table, cursor);
        if (cand && cand->text)
            word = g_strdup(cand->text);
    }
    if (!word)
        word = top_suggestion(roman);

    const gchar *chosen = word ? word : roman;
    GString *full = g_string_new(chosen);
    if (trailing && trailing[0])
        g_string_append(full, trailing);

    commit_string((IBusEngine *)self, full->str);
    if (learn && word)
    {
        akshar_ime_confirm_word(roman, word);
    }
    if (trailing && (strstr(trailing, "।") || strchr(trailing, '?') || strchr(trailing, '!')))
        set_prev_word(self, "");
    else if (word)
        set_prev_word(self, word);
    else
        set_prev_word(self, "");

    self->can_undo_commit = TRUE;
    g_string_assign(self->last_roman, roman);
    g_string_assign(self->last_committed, full->str);

    g_string_free(full, TRUE);
    g_free(word);
    g_free(roman);
    clear_preedit(self);
}

static void toggle_mode(IBusDevanagariEngine *self)
{
    if (self->preedit->len > 0)
        commit_raw_preedit(self);
    self->english_mode = !self->english_mode;
    reset_undo(self);
    update_mode_property(self);
}

// --- Key handling ---

static gboolean ibus_devanagari_engine_process_key_event(IBusEngine *engine, guint keyval,
                                                         guint keycode, guint modifiers)
{
    IBusDevanagariEngine *self = (IBusDevanagariEngine *)engine;
    (void)keycode;

    if (modifiers & IBUS_RELEASE_MASK)
        return FALSE;

    // Mode toggle: Shift+Space or F9 switches Nepali <-> English pass-through.
    if ((keyval == IBUS_KEY_space && (modifiers & IBUS_SHIFT_MASK) &&
         !(modifiers & (IBUS_CONTROL_MASK | IBUS_MOD1_MASK | IBUS_SUPER_MASK))) ||
        (keyval == IBUS_KEY_F9 &&
         !(modifiers & (IBUS_CONTROL_MASK | IBUS_MOD1_MASK | IBUS_SUPER_MASK))))
    {
        toggle_mode(self);
        return TRUE;
    }

    if (modifiers & (IBUS_CONTROL_MASK | IBUS_MOD1_MASK | IBUS_SUPER_MASK))
        return FALSE;

    if (self->english_mode)
        return FALSE;

    gboolean has_preedit = self->preedit->len > 0;

    if (has_preedit && ibus_lookup_table_get_number_of_candidates(self->table) > 0)
    {
        switch (keyval)
        {
        case IBUS_KEY_Up:
            ibus_lookup_table_cursor_up(self->table);
            ibus_engine_update_lookup_table(engine, self->table, TRUE);
            return TRUE;
        case IBUS_KEY_Down:
            ibus_lookup_table_cursor_down(self->table);
            ibus_engine_update_lookup_table(engine, self->table, TRUE);
            return TRUE;
        case IBUS_KEY_Page_Up:
            ibus_lookup_table_page_up(self->table);
            ibus_engine_update_lookup_table(engine, self->table, TRUE);
            return TRUE;
        case IBUS_KEY_Page_Down:
            ibus_lookup_table_page_down(self->table);
            ibus_engine_update_lookup_table(engine, self->table, TRUE);
            return TRUE;
        }
    }

    switch (keyval)
    {
    case IBUS_KEY_Return:
    case IBUS_KEY_KP_Enter:
        if (!has_preedit)
        {
            reset_undo(self);
            return FALSE;
        }
        if (modifiers & IBUS_SHIFT_MASK)
            commit_raw_preedit(self);
        else
            commit_preedit(self, TRUE, NULL);
        return TRUE;
    case IBUS_KEY_Tab:
        if (!has_preedit)
        {
            reset_undo(self);
            return FALSE;
        }
        commit_preedit(self, TRUE, NULL);
        return TRUE;
    case IBUS_KEY_space:
        if (!has_preedit)
        {
            reset_undo(self);
            return FALSE;
        }
        commit_preedit(self, TRUE, " ");
        return TRUE;
    case IBUS_KEY_Escape:
        // Never lose typed text: Escape commits raw Latin preedit.
        if (!has_preedit)
            return FALSE;
        commit_raw_preedit(self);
        return TRUE;
    case IBUS_KEY_Left:
        if (!has_preedit)
        {
            reset_undo(self);
            return FALSE;
        }
        if (self->cursor_pos > 0)
        {
            self->cursor_pos--;
            update_preedit_and_lookup(self);
        }
        return TRUE;
    case IBUS_KEY_Right:
        if (!has_preedit)
        {
            reset_undo(self);
            return FALSE;
        }
        if (self->cursor_pos < self->preedit->len)
        {
            self->cursor_pos++;
            update_preedit_and_lookup(self);
        }
        return TRUE;
    case IBUS_KEY_Home:
        if (!has_preedit)
            return FALSE;
        self->cursor_pos = 0;
        update_preedit_and_lookup(self);
        return TRUE;
    case IBUS_KEY_End:
        if (!has_preedit)
            return FALSE;
        self->cursor_pos = self->preedit->len;
        update_preedit_and_lookup(self);
        return TRUE;
    case IBUS_KEY_Delete:
        if (!has_preedit)
        {
            reset_undo(self);
            return FALSE;
        }
        if (self->cursor_pos < self->preedit->len)
        {
            g_string_erase(self->preedit, self->cursor_pos, 1);
            update_preedit_and_lookup(self);
        }
        return TRUE;
    case IBUS_KEY_BackSpace:
        if (!has_preedit)
        {
            // Undo last committed word back into preedit when possible.
            if (self->can_undo_commit && self->last_roman->len > 0)
            {
                glong del_chars = g_utf8_strlen(self->last_committed->str, -1);
                g_string_assign(self->preedit, self->last_roman->str);
                self->cursor_pos = self->preedit->len;
                reset_undo(self);
                if (del_chars > 0)
                    ibus_engine_delete_surrounding_text(engine, -(gint)del_chars, (guint)del_chars);
                update_preedit_and_lookup(self);
                return TRUE;
            }
            return FALSE;
        }
        if (self->cursor_pos > 0)
        {
            g_string_erase(self->preedit, self->cursor_pos - 1, 1);
            self->cursor_pos--;
            update_preedit_and_lookup(self);
        }
        return TRUE;
    }

    // Direct candidate selection with number keys 1-8 when NOT buffering a digit/token.
    if (has_preedit && keyval >= '1' && keyval <= '8' &&
        !is_ascii_digit(self->preedit->str[0]) && self->preedit->str[0] != '@' &&
        self->preedit->str[0] != '#' && strstr(self->preedit->str, "://") == NULL &&
        strchr(self->preedit->str, '@') == NULL)
    {
        guint idx = keyval - '1';
        guint n = ibus_lookup_table_get_number_of_candidates(self->table);
        if (idx < n)
        {
            ibus_lookup_table_set_cursor_pos(self->table, idx);
            commit_preedit(self, TRUE, NULL);
            return TRUE;
        }
    }

    // Letters and special-token characters build the preedit at cursor_pos.
    if (is_token_buffer_char(self, keyval))
    {
        reset_undo(self);
        g_string_insert_c(self->preedit, (gssize)self->cursor_pos, (gchar)keyval);
        self->cursor_pos++;
        update_preedit_and_lookup(self);
        return TRUE;
    }

    // Remaining printable ASCII: commit pending word first, then map digits / '.' only.
    if (keyval >= 0x21 && keyval <= 0x7e)
    {
        if (has_preedit)
            commit_preedit(self, TRUE, NULL);
        reset_undo(self);
        gchar symbol[2] = {(gchar)keyval, '\0'};
        if (keyval == '.' || is_ascii_digit(keyval))
        {
            gchar *mapped = top_suggestion(symbol);
            commit_string(engine, mapped ? mapped : symbol);
            if (keyval == '.')
                set_prev_word(self, "");
            g_free(mapped);
        }
        else
        {
            commit_string(engine, symbol);
            if (keyval == '?' || keyval == '!')
                set_prev_word(self, "");
        }
        return TRUE;
    }

    switch (keyval)
    {
    case IBUS_KEY_Insert:
        if (has_preedit)
            commit_preedit(self, TRUE, NULL);
        reset_undo(self);
        break;
    }
    return FALSE;
}

static void ibus_devanagari_engine_candidate_clicked(IBusEngine *engine, guint index,
                                                     guint button, guint state)
{
    IBusDevanagariEngine *self = (IBusDevanagariEngine *)engine;
    (void)button;
    (void)state;
    guint n = ibus_lookup_table_get_number_of_candidates(self->table);
    guint page_start = ibus_lookup_table_get_cursor_pos(self->table) -
                       ibus_lookup_table_get_cursor_in_page(self->table);
    guint target = page_start + index;
    if (target < n)
    {
        ibus_lookup_table_set_cursor_pos(self->table, target);
        commit_preedit(self, TRUE, NULL);
    }
}

static void ibus_devanagari_engine_property_activate(IBusEngine *engine, const gchar *prop_name,
                                                     guint prop_state)
{
    (void)prop_state;
    if (prop_name && strcmp(prop_name, "akshar.mode") == 0)
        toggle_mode((IBusDevanagariEngine *)engine);
}

static void ibus_devanagari_engine_focus_in(IBusEngine *engine)
{
    IBusDevanagariEngine *self = (IBusDevanagariEngine *)engine;
    akshar_ime_set_context_word(self->prev_word->str);
    if (self->props)
        ibus_engine_register_properties(engine, self->props);
    update_mode_property(self);
    IBUS_ENGINE_CLASS(ibus_devanagari_engine_parent_class)->focus_in(engine);
}

static void ibus_devanagari_engine_enable(IBusEngine *engine)
{
    IBusDevanagariEngine *self = (IBusDevanagariEngine *)engine;
    if (self->props)
        ibus_engine_register_properties(engine, self->props);
    update_mode_property(self);
    IBUS_ENGINE_CLASS(ibus_devanagari_engine_parent_class)->enable(engine);
}

// Focus leaving commits raw text safely without polluting user learning.
static void ibus_devanagari_engine_focus_out(IBusEngine *engine)
{
    IBusDevanagariEngine *self = (IBusDevanagariEngine *)engine;
    if (self->preedit->len > 0)
        commit_preedit(self, FALSE, NULL);
    reset_undo(self);
    akshar_ime_flush_dictionary();
    IBUS_ENGINE_CLASS(ibus_devanagari_engine_parent_class)->focus_out(engine);
}

static void ibus_devanagari_engine_disable(IBusEngine *engine)
{
    IBusDevanagariEngine *self = (IBusDevanagariEngine *)engine;
    if (self->preedit->len > 0)
        commit_preedit(self, FALSE, NULL);
    reset_undo(self);
    akshar_ime_flush_dictionary();
    IBUS_ENGINE_CLASS(ibus_devanagari_engine_parent_class)->disable(engine);
}

static void ibus_devanagari_engine_reset(IBusEngine *engine)
{
    IBusDevanagariEngine *self = (IBusDevanagariEngine *)engine;
    clear_preedit(self);
    reset_undo(self);
    set_prev_word(self, "");
    IBUS_ENGINE_CLASS(ibus_devanagari_engine_parent_class)->reset(engine);
}

// --- Lifecycle ---

static void ibus_devanagari_engine_init(IBusDevanagariEngine *self)
{
    self->preedit = g_string_new("");
    self->prev_word = g_string_new("");
    self->last_roman = g_string_new("");
    self->last_committed = g_string_new("");
    self->cursor_pos = 0;
    self->english_mode = FALSE;
    self->can_undo_commit = FALSE;

    self->table = ibus_lookup_table_new(LOOKUP_PAGE_SIZE, 0, TRUE, TRUE);
    ibus_lookup_table_set_orientation(self->table, IBUS_ORIENTATION_HORIZONTAL);
    g_object_ref_sink(self->table);

    self->props = ibus_prop_list_new();
    g_object_ref_sink(self->props);
    self->mode_prop = ibus_property_new("akshar.mode", PROP_TYPE_NORMAL,
                                        ibus_text_new_from_string("ने"), NULL,
                                        ibus_text_new_from_string("Akshar: Nepali mode"), TRUE,
                                        TRUE, PROP_STATE_UNCHECKED, NULL);
    g_object_ref_sink(self->mode_prop);
    ibus_prop_list_append(self->props, self->mode_prop);

    if (g_instances++ == 0)
        akshar_ime_engine_init();
}

static void ibus_devanagari_engine_finalize(GObject *object)
{
    IBusDevanagariEngine *self = (IBusDevanagariEngine *)object;
    g_clear_object(&self->table);
    g_clear_object(&self->mode_prop);
    g_clear_object(&self->props);
    if (self->preedit)
    {
        g_string_free(self->preedit, TRUE);
        self->preedit = NULL;
    }
    if (self->prev_word)
    {
        g_string_free(self->prev_word, TRUE);
        self->prev_word = NULL;
    }
    if (self->last_roman)
    {
        g_string_free(self->last_roman, TRUE);
        self->last_roman = NULL;
    }
    if (self->last_committed)
    {
        g_string_free(self->last_committed, TRUE);
        self->last_committed = NULL;
    }
    if (--g_instances == 0)
        akshar_ime_engine_destroy();
    G_OBJECT_CLASS(ibus_devanagari_engine_parent_class)->finalize(object);
}

static void ibus_devanagari_engine_class_init(IBusDevanagariEngineClass *klass)
{
    IBusEngineClass *engine_class = IBUS_ENGINE_CLASS(klass);
    engine_class->process_key_event = ibus_devanagari_engine_process_key_event;
    engine_class->candidate_clicked = ibus_devanagari_engine_candidate_clicked;
    engine_class->property_activate = ibus_devanagari_engine_property_activate;
    engine_class->focus_in = ibus_devanagari_engine_focus_in;
    engine_class->enable = ibus_devanagari_engine_enable;
    engine_class->focus_out = ibus_devanagari_engine_focus_out;
    engine_class->disable = ibus_devanagari_engine_disable;
    engine_class->reset = ibus_devanagari_engine_reset;
    G_OBJECT_CLASS(klass)->finalize = ibus_devanagari_engine_finalize;
}

int main(int argc, char **argv)
{
    ibus_init();
    IBusBus *bus = ibus_bus_new();
    if (!ibus_bus_is_connected(bus))
    {
        g_object_unref(bus);
        return 1;
    }
    IBusFactory *factory = ibus_factory_new(ibus_bus_get_connection(bus));
    ibus_factory_add_engine(factory, ENGINE_BASE_NAME, IBUS_TYPE_DEVANAGARI_ENGINE);
    if (argc > 1 && strcmp(argv[1], "--ibus") == 0 &&
        !ibus_bus_request_name(bus, "org.freedesktop.IBus.AksharNepali", 0))
    {
        g_object_unref(factory);
        g_object_unref(bus);
        return 1;
    }
    ibus_main();
    g_object_unref(factory);
    g_object_unref(bus);
    return 0;
}
