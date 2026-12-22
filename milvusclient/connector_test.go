/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * openGauss is licensed under Mulan PSL v2.
 * You can use this software according to the terms and conditions of the Mulan PSL v2.
 * You may obtain a copy of Mulan PSL v2 at:
 *
 *          http://license.coscl.org.cn/MulanPSL2
 *
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
 * EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
 * MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
 * See the Mulan PSL v2 for more details.
 */

package milvusclient

import (
	"context"
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/rand"
	"crypto/tls"
	"crypto/x509"
	"database/sql/driver"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math/big"
	"net"
	"strings"
	"sync"
	"syscall"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
)

func TestAppendBehaviorCompatOption(t *testing.T) {
	tests := []struct {
		name        string
		current     string
		wantUpdated string
		wantChanged bool
	}{
		{name: "empty", current: "", wantUpdated: "accept_empty_str", wantChanged: true},
		{name: "whitespace and commas", current: " ,  , ", wantUpdated: "accept_empty_str", wantChanged: true},
		{name: "single existing", current: "sql_mode_full_group", wantUpdated: "sql_mode_full_group,accept_empty_str", wantChanged: true},
		{name: "multiple existing", current: "display_leading_zero, sql_mode_full_group", wantUpdated: "display_leading_zero,sql_mode_full_group,accept_empty_str", wantChanged: true},
		{name: "already sole option", current: "accept_empty_str", wantUpdated: "accept_empty_str", wantChanged: false},
		{name: "already present with spaces", current: "sql_mode_full_group, accept_empty_str , display_leading_zero", wantUpdated: "sql_mode_full_group, accept_empty_str , display_leading_zero", wantChanged: false},
		{name: "case insensitive existing", current: "SQL_MODE_FULL_GROUP,ACCEPT_EMPTY_STR", wantUpdated: "SQL_MODE_FULL_GROUP,ACCEPT_EMPTY_STR", wantChanged: false},
		{name: "substring does not match", current: "custom_accept_empty_str_v2", wantUpdated: "custom_accept_empty_str_v2,accept_empty_str", wantChanged: true},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got, changed := appendBehaviorCompatOption(tc.current, acceptEmptyStrCompatOption)
			require.Equal(t, tc.wantChanged, changed)
			require.Equal(t, tc.wantUpdated, got)
		})
	}
}

type fakeSessionQuery struct {
	query string
	args  []driver.NamedValue
}

type fakeSessionRows struct {
	values []driver.Value
	read   bool
	closed bool
	err    error
}

func (r *fakeSessionRows) Columns() []string { return []string{"v"} }
func (r *fakeSessionRows) Close() error {
	r.closed = true
	return nil
}
func (r *fakeSessionRows) Next(dest []driver.Value) error {
	if r.err != nil {
		return r.err
	}
	if r.read {
		return io.EOF
	}
	r.read = true
	copy(dest, r.values)
	return nil
}

type fakeSessionConn struct {
	handler func(ctx context.Context, query string, args []driver.NamedValue) (driver.Rows, error)
	queries []fakeSessionQuery
	closed  bool
}

func (c *fakeSessionConn) Prepare(string) (driver.Stmt, error) { return nil, errors.New("unused") }
func (c *fakeSessionConn) Close() error {
	c.closed = true
	return nil
}
func (c *fakeSessionConn) Begin() (driver.Tx, error) { return nil, errors.New("unused") }
func (c *fakeSessionConn) QueryContext(ctx context.Context, query string, args []driver.NamedValue) (driver.Rows, error) {
	copied := append([]driver.NamedValue(nil), args...)
	c.queries = append(c.queries, fakeSessionQuery{query: query, args: copied})
	return c.handler(ctx, query, copied)
}

func TestConfigureSQLSession(t *testing.T) {
	setConfigErr := errors.New("set_config rejected")
	cases := []struct {
		name           string
		compat         driver.Value
		behavior       driver.Value
		hasBehavior    bool
		wantSetConfig  string
		setConfigErr   error
		wantQueryCount int
	}{
		{
			name:           "A mode appends without clobbering existing options",
			compat:         "A",
			behavior:       "sql_mode_full_group,display_leading_zero",
			hasBehavior:    true,
			wantSetConfig:  "sql_mode_full_group,display_leading_zero,accept_empty_str",
			wantQueryCount: 3,
		},
		{
			name:           "A mode handles NULL empty behavior_compat_options",
			compat:         []byte("A"),
			behavior:       nil,
			hasBehavior:    true,
			wantSetConfig:  "accept_empty_str",
			wantQueryCount: 3,
		},
		{
			name:           "A mode skips set_config when already enabled",
			compat:         "A",
			behavior:       "sql_mode_full_group, accept_empty_str",
			hasBehavior:    true,
			wantQueryCount: 2,
		},
		{
			name:           "PG mode does not query or alter behavior_compat_options",
			compat:         "PG",
			wantQueryCount: 1,
		},
		{
			name:           "propagates error from set_config",
			compat:         "A",
			behavior:       "",
			hasBehavior:    true,
			setConfigErr:   setConfigErr,
			wantQueryCount: 3,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var rowsList []*fakeSessionRows
			newRows := func(val driver.Value) *fakeSessionRows {
				r := &fakeSessionRows{values: []driver.Value{val}}
				rowsList = append(rowsList, r)
				return r
			}
			conn := &fakeSessionConn{
				handler: func(_ context.Context, query string, args []driver.NamedValue) (driver.Rows, error) {
					switch query {
					case "SHOW sql_compatibility":
						return newRows(tc.compat), nil
					case "SHOW behavior_compat_options":
						if !tc.hasBehavior {
							return nil, fmt.Errorf("unexpected query %q", query)
						}
						return newRows(tc.behavior), nil
					case "SELECT pg_catalog.set_config('behavior_compat_options', $1, false)":
						if tc.setConfigErr != nil {
							return nil, tc.setConfigErr
						}
						if tc.wantSetConfig == "" {
							return nil, fmt.Errorf("unexpected query %q", query)
						}
						require.Len(t, args, 1)
						require.Equal(t, tc.wantSetConfig, args[0].Value)
						return newRows(args[0].Value), nil
					default:
						return nil, fmt.Errorf("unexpected query %q", query)
					}
				},
			}
			err := configureSQLSession(context.Background(), conn)
			if tc.setConfigErr != nil {
				require.ErrorIs(t, err, tc.setConfigErr)
			} else {
				require.NoError(t, err)
			}
			require.Len(t, conn.queries, tc.wantQueryCount)
			for _, r := range rowsList {
				require.True(t, r.closed)
			}
		})
	}
}

func TestBoundedConnectorClosesConnOnSessionConfigFailure(t *testing.T) {
	dsn, peerDone, _ := sessionConfigTCPPeer(t, false)
	connector, err := newBoundedConnector(dsn, 2*time.Second)
	require.NoError(t, err)
	conn, err := connector.Connect(context.Background())
	require.Error(t, err)
	require.Nil(t, conn)
	require.NoError(t, <-peerDone)
}

func TestNewClosesConnOnStalledSessionConfig(t *testing.T) {
	for _, cancelQuery := range []bool{false, true} {
		t.Run(fmt.Sprintf("cancel=%t", cancelQuery), func(t *testing.T) {
			dsn, peerDone, queryReceived := sessionConfigTCPPeer(t, true)
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()
			timeout := 200 * time.Millisecond
			wantErr := context.DeadlineExceeded
			if cancelQuery {
				timeout = 2 * time.Second
				wantErr = context.Canceled
			}
			result := make(chan error, 1)
			started := time.Now()
			go func() {
				client, err := New(ctx, &ClientConfig{DSN: dsn, ConnectTimeout: timeout})
				if client != nil {
					_ = client.Close(context.Background())
				}
				result <- err
			}()
			select {
			case <-queryReceived:
			case <-time.After(time.Second):
				t.Fatal("session configuration query was not received")
			}
			if cancelQuery {
				cancel()
			}
			select {
			case err := <-result:
				require.ErrorIs(t, err, wantErr)
				require.Less(t, time.Since(started), time.Second)
			case <-time.After(time.Second):
				t.Fatal("New remained blocked in session configuration")
			}
			select {
			case err := <-peerDone:
				require.NoError(t, err, "original physical connection must close")
			case <-time.After(time.Second):
				t.Fatal("session configuration socket remained open")
			}
		})
	}
}

type sessionPeerOptions struct {
	stallStartup bool
	stallAt      string
	partialRow   bool
	failCancel   bool
	rejectCommit bool
	tlsConfig    *tls.Config
	cancelSeen   chan struct{}
	cancelDone   chan error
	accepted     chan struct{}
}

func sessionConfigTCPPeer(t *testing.T, stall bool, options ...sessionPeerOptions) (string, <-chan error, <-chan struct{}) {
	t.Helper()
	listener, err := net.Listen("tcp", "127.0.0.1:0")
	require.NoError(t, err)
	t.Cleanup(func() { _ = listener.Close() })
	var option sessionPeerOptions
	if len(options) != 0 {
		option = options[0]
	} else if stall {
		option.stallAt = "SHOW sql_compatibility"
	}
	queryReceived := make(chan struct{})
	peerDone := make(chan error, 16)
	var signaled, stalled sync.Once
	go func() {
		for {
			peer, err := listener.Accept()
			if err != nil {
				return
			}
			go func(peer net.Conn) {
				defer peer.Close()
				socket := peer
				t.Cleanup(func() { _ = socket.Close() })
				err := func() error {
					// Fixture protection is deliberately later than the driver's 10s
					// cancellation budget; it must never create a false success.
					_ = peer.SetDeadline(time.Now().Add(20 * time.Second))
					readMsg := func(hasTag bool) (byte, []byte, error) {
						var tag byte
						if hasTag {
							buf := []byte{0}
							if _, err := io.ReadFull(peer, buf); err != nil {
								return 0, nil, err
							}
							tag = buf[0]
						}
						hdr := make([]byte, 4)
						if _, err := io.ReadFull(peer, hdr); err != nil {
							return 0, nil, err
						}
						size := int(binary.BigEndian.Uint32(hdr))
						if size < 4 || size > 65536 {
							return 0, nil, fmt.Errorf("invalid frame length %d", size)
						}
						body := make([]byte, size-4)
						_, err := io.ReadFull(peer, body)
						return tag, body, err
					}
					send := func(tag byte, body string) error {
						frame := binary.BigEndian.AppendUint32([]byte{tag}, uint32(len(body)+4))
						_, err := peer.Write(append(frame, body...))
						return err
					}
					_, startup, err := readMsg(false)
					if err != nil {
						// TLS cancellation can close before writing any packet.
						if errors.Is(err, io.EOF) {
							return nil
						}
						return err
					}
					if len(startup) >= 4 && binary.BigEndian.Uint32(startup) == 80877102 {
						if option.cancelSeen != nil {
							close(option.cancelSeen)
						}
						_, err := io.Copy(io.Discard, peer)
						if option.cancelDone != nil {
							option.cancelDone <- err
						}
						return nil
					}
					if option.stallStartup {
						signaled.Do(func() { close(queryReceived) })
						_, err := io.Copy(io.Discard, peer)
						return err
					}
					if option.tlsConfig != nil {
						if len(startup) != 4 || binary.BigEndian.Uint32(startup) != 80877103 {
							return fmt.Errorf("expected SSL request")
						}
						if _, err := peer.Write([]byte("S")); err != nil {
							return err
						}
						secured := tls.Server(peer, option.tlsConfig)
						if err := secured.Handshake(); err != nil {
							return err
						}
						peer = secured
						if _, _, err = readMsg(false); err != nil {
							return err
						}
					}
					if option.accepted != nil {
						option.accepted <- struct{}{}
					}
					if err := send('R', "\x00\x00\x00\x00"); err != nil {
						return err
					}
					if err := send('Z', "I"); err != nil {
						return err
					}
					status := "I"
					for {
						tag, body, err := readMsg(true)
						if errors.Is(err, io.EOF) {
							return nil
						}
						if err != nil {
							return err
						}
						if tag == 'X' {
							_, err := io.Copy(io.Discard, peer)
							return err
						}
						// ListDatabase's parameterized catalog lookup returns no rows.
						switch tag {
						case 'C':
							if err := send('3', ""); err != nil {
								return err
							}
							continue
						case 'P':
							if err := send('1', ""); err != nil {
								return err
							}
							continue
						case 'D':
							if body[0] == 'S' {
								if err := send('t', "\x00\x02\x00\x00\x00\x19\x00\x00\x00\x19"); err != nil {
									return err
								}
							}
							if err := send('n', ""); err != nil {
								return err
							}
							continue
						case 'B':
							if err := send('2', ""); err != nil {
								return err
							}
							continue
						case 'E':
							if err := send('C', "SELECT 0\x00"); err != nil {
								return err
							}
							continue
						case 'S':
							if err := send('Z', status); err != nil {
								return err
							}
							continue
						}
						if tag != 'Q' {
							return fmt.Errorf("unexpected message %q", tag)
						}
						query := strings.TrimSuffix(string(body), "\x00")
						target := option.stallAt != "" && strings.HasPrefix(query, option.stallAt)
						stopHere := false
						if target {
							stalled.Do(func() { stopHere = true })
						}
						if stopHere {
							if option.partialRow {
								if err := sendTextRow(send, "version"); err != nil {
									return err
								}
							}
							if option.failCancel {
								_ = listener.Close()
							}
							signaled.Do(func() { close(queryReceived) })
							_, err := io.Copy(io.Discard, peer)
							return err
						}
						if len(options) == 0 && !stall {
							signaled.Do(func() { close(queryReceived) })
							if err := send('E', "SERROR\x00C42704\x00Munrecognized parameter\x00\x00"); err != nil {
								return err
							}
						} else {
							switch {
							case query == "SHOW sql_compatibility":
								if err := sendTextRow(send, "PG"); err != nil {
									return err
								}
								if err := send('C', "SHOW\x00"); err != nil {
									return err
								}
							case query == "SELECT version()":
								if err := sendTextRow(send, "version"); err != nil {
									return err
								}
								if err := send('C', "SELECT 1\x00"); err != nil {
									return err
								}
							case strings.HasPrefix(query, "BEGIN"):
								status = "T"
								if err := send('C', "BEGIN\x00"); err != nil {
									return err
								}
							case query == "COMMIT" || query == "ROLLBACK":
								status = "I"
								if query == "COMMIT" && option.rejectCommit {
									if err := send('E', "SERROR\x00C42501\x00Mpermission denied\x00\x00"); err != nil {
										return err
									}
								} else {
									if err := send('C', query+"\x00"); err != nil {
										return err
									}
								}
							default:
								if err := send('I', ""); err != nil {
									return err
								}
							}
						}
						if err := send('Z', status); err != nil {
							return err
						}
					}
				}()
				peerDone <- err
			}(peer)
		}
	}()
	_, port, _ := net.SplitHostPort(listener.Addr().String())
	mode := "disable"
	if option.tlsConfig != nil {
		mode = "require"
	}
	return "host=127.0.0.1 port=" + port + " user=test dbname=postgres sslmode=" + mode, peerDone, queryReceived
}

func sendTextRow(send func(byte, string) error, value string) error {
	// One text column: name, table/attribute, text OID, size, modifier, format.
	if err := send('T', "\x00\x01v\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x19\xff\xff\xff\xff\xff\xff\x00\x00"); err != nil {
		return err
	}
	body := binary.BigEndian.AppendUint32([]byte{0, 1}, uint32(len(value)))
	return send('D', string(append(body, value...)))
}

func TestNewBoundsInitialPing(t *testing.T) {
	for _, budget := range []string{"connect", "caller", "dsn", "cancel"} {
		t.Run(budget, func(t *testing.T) {
			dsn, closed, received := sessionConfigTCPPeer(t, false, sessionPeerOptions{stallAt: ";"})
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()
			timeout := 200 * time.Millisecond
			want := error(context.DeadlineExceeded)
			switch budget {
			case "caller":
				var deadlineCancel context.CancelFunc
				ctx, deadlineCancel = context.WithTimeout(ctx, timeout)
				defer deadlineCancel()
				timeout = 2 * time.Second
			case "dsn":
				dsn += " connect_timeout=1"
				timeout = 3 * time.Second
			case "cancel":
				timeout = 2 * time.Second
				want = context.Canceled
			}
			result := make(chan error, 1)
			go func() {
				client, err := New(ctx, &ClientConfig{DSN: dsn, ConnectTimeout: timeout})
				if client != nil {
					_ = client.Close(context.Background())
				}
				result <- err
			}()
			awaitPeerSignal(t, received, time.Second)
			if budget == "cancel" {
				cancel()
			}
			err := awaitPeerError(t, result, 1500*time.Millisecond)
			require.ErrorIs(t, err, want)
			var detail *Error
			require.ErrorAs(t, err, &detail)
			require.Equal(t, StageConnect, detail.Stage)
			require.NoError(t, awaitPeerError(t, closed, time.Second))
		})
	}
}

func TestServerVersionCancellationReleasesConnections(t *testing.T) {
	key, err := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	require.NoError(t, err)
	template := &x509.Certificate{SerialNumber: big.NewInt(1), NotBefore: time.Now().Add(-time.Hour), NotAfter: time.Now().Add(time.Hour)}
	der, err := x509.CreateCertificate(rand.Reader, template, template, &key.PublicKey, key)
	require.NoError(t, err)
	secure := &tls.Config{Certificates: []tls.Certificate{{Certificate: [][]byte{der}, PrivateKey: key}}, MinVersion: tls.VersionTLS12}
	for _, scenario := range []string{"cancel", "deadline", "rows", "dial failure", "TLS", "fallback", "cancel EOF"} {
		t.Run(scenario, func(t *testing.T) {
			option := sessionPeerOptions{stallAt: "SELECT version()", partialRow: scenario == "rows", failCancel: scenario == "dial failure"}
			if scenario == "TLS" {
				option.tlsConfig = secure
			}
			if scenario == "cancel EOF" {
				option.cancelSeen = make(chan struct{})
				option.cancelDone = make(chan error, 1)
			}
			dsn, closed, received := sessionConfigTCPPeer(t, false, option)
			var firstClosed <-chan error
			var firstStartup <-chan struct{}
			if scenario == "fallback" {
				var first string
				first, firstClosed, firstStartup = sessionConfigTCPPeer(t, false, sessionPeerOptions{stallStartup: true})
				_, ports, _ := strings.Cut(first, "port=")
				port, _, _ := strings.Cut(ports, " ")
				dsn = strings.Replace(dsn, "host=127.0.0.1", "host=127.0.0.1,127.0.0.1", 1)
				dsn = strings.Replace(dsn, "port=", "port="+port+",", 1)
			}
			client, err := New(context.Background(), &ClientConfig{DSN: dsn, MaxIdleConns: 1, ConnectTimeout: 2 * time.Second})
			require.NoError(t, err)
			t.Cleanup(func() { _ = client.Close(context.Background()) })
			if scenario == "fallback" {
				awaitPeerSignal(t, firstStartup, time.Second)
				require.NoError(t, awaitPeerError(t, firstClosed, time.Second))
			}
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()
			want := error(context.Canceled)
			if scenario == "deadline" {
				var deadlineCancel context.CancelFunc
				ctx, deadlineCancel = context.WithTimeout(ctx, 200*time.Millisecond)
				defer deadlineCancel()
				want = context.DeadlineExceeded
			}
			result := make(chan error, 1)
			go func() {
				_, err := client.GetServerVersion(ctx, NewGetServerVersionOption())
				result <- err
			}()
			awaitPeerSignal(t, received, time.Second)
			started := time.Now()
			if scenario != "deadline" {
				cancel()
			}
			require.ErrorIs(t, awaitPeerError(t, result, time.Second), want)
			// Cancelling before the client consumes the partial row may close
			// TCP with RST instead of FIN. Both prove the peer was released.
			closeErr := awaitPeerError(t, closed, time.Second)
			if !option.partialRow || !errors.Is(closeErr, syscall.ECONNRESET) {
				require.NoError(t, closeErr)
			}
			if scenario == "cancel EOF" {
				awaitPeerSignal(t, option.cancelSeen, time.Second)
				select {
				case err := <-option.cancelDone:
					t.Fatalf("cancel connection closed before its independent budget: %v", err)
				default:
				}
				require.NoError(t, awaitPeerError(t, option.cancelDone, 11*time.Second))
				require.GreaterOrEqual(t, time.Since(started), 9*time.Second)
				require.Less(t, time.Since(started), 11*time.Second)
			}
			if scenario != "dial failure" {
				version, err := client.GetServerVersion(context.Background(), NewGetServerVersionOption())
				require.NoError(t, err)
				require.Equal(t, "version", version)
			}
			closeCtx, closeCancel := context.WithTimeout(context.Background(), time.Second)
			defer closeCancel()
			require.NoError(t, client.Close(closeCtx))
			require.NoError(t, client.Close(closeCtx))
		})
	}
}

func TestCompletedRequestsDoNotCancelReusedConnection(t *testing.T) {
	accepted := make(chan struct{}, 16)
	dsn, _, _ := sessionConfigTCPPeer(t, false, sessionPeerOptions{accepted: accepted})
	client, err := New(context.Background(), &ClientConfig{DSN: dsn, MaxIdleConns: 1})
	require.NoError(t, err)
	awaitPeerSignal(t, accepted, time.Second)
	defer client.Close(context.Background())
	for _, transaction := range []bool{false, true} {
		ctx, cancel := context.WithCancel(context.Background())
		if transaction {
			names, err := client.ListDatabase(ctx, NewListDatabaseOption())
			require.NoError(t, err)
			require.Equal(t, []string{"default"}, names)
		} else {
			_, err := client.GetServerVersion(ctx, NewGetServerVersionOption())
			require.NoError(t, err)
		}
		cancel()
		for i := 0; i < 3; i++ {
			_, err := client.GetServerVersion(context.Background(), NewGetServerVersionOption())
			require.NoError(t, err)
		}
		require.EqualValues(t, 1, client.Stats().OpenConnections)
		select {
		case <-accepted:
			t.Fatal("completed request's context closed the reused physical connection")
		default:
		}
	}
}

func TestManagementTransactionCancellation(t *testing.T) {
	for _, phase := range []string{"BEGIN", "COMMIT", "reject"} {
		t.Run(phase, func(t *testing.T) {
			dsn, closed, received := sessionConfigTCPPeer(t, false, sessionPeerOptions{stallAt: phase, rejectCommit: phase == "reject"})
			client, err := New(context.Background(), &ClientConfig{DSN: dsn, MaxIdleConns: 1})
			require.NoError(t, err)
			defer client.Close(context.Background())
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()
			if phase == "reject" {
				_, err := client.ListDatabase(ctx, NewListDatabaseOption())
				require.ErrorIs(t, err, ErrPermissionDenied)
				require.NotErrorIs(t, err, ErrCommitUnknown)
				var detail *Error
				require.ErrorAs(t, err, &detail)
				require.Equal(t, "42501", detail.SQLState())
				return
			}
			result := make(chan error, 1)
			go func() {
				if phase == "BEGIN" {
					result <- client.CreateCollection(ctx, NewCreateCollectionOption("collection", scalarSchema()))
				} else {
					_, err := client.ListDatabase(ctx, NewListDatabaseOption())
					result <- err
				}
			}()
			awaitPeerSignal(t, received, time.Second)
			cancel()
			err = awaitPeerError(t, result, time.Second)
			if phase == "COMMIT" {
				require.ErrorIs(t, err, ErrCommitUnknown)
			} else {
				require.ErrorIs(t, err, context.Canceled)
			}
			require.NoError(t, awaitPeerError(t, closed, time.Second))
		})
	}
}

func awaitPeerSignal(t *testing.T, ch <-chan struct{}, budget time.Duration) {
	t.Helper()
	select {
	case <-ch:
	case <-time.After(budget):
		t.Fatal("peer event exceeded budget")
	}
}

func awaitPeerError(t *testing.T, ch <-chan error, budget time.Duration) error {
	t.Helper()
	select {
	case err := <-ch:
		return err
	case <-time.After(budget):
		t.Fatal("operation exceeded budget")
		return nil
	}
}
